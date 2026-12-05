"""Compare existing CTR models across larger batches and bounded HTTP arrival rates."""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from adtech_lab.common import environment, write_json
from adtech_lab.criteo_experiment import file_sha256
from adtech_lab.data import Record
from adtech_lab.models import Predictor, ProbabilityModel, resolve_device
from adtech_lab.real_data_labs import run_workers
from adtech_lab.training import benchmark_model


def run_sweep(
    training: Path,
    data: Path,
    output: Path,
    *,
    start_row: int = 80001,
    rows: int = 4096,
    models: tuple[str, ...] = ("logistic", "mlp", "dlrm"),
    devices: tuple[str, ...] = ("cpu", "cuda"),
    batches: tuple[int, ...] = (1, 8, 32, 64, 256, 1024, 4096),
    repeats: int = 3,
    iterations: int = 100,
    warmup: int = 20,
    threads: int = 4,
    http_rates: tuple[float, ...] = (40, 160, 640),
    http_batches: tuple[int, ...] = (1, 64),
    http_duration: float = 6,
    base_port: int = 19480,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite sweep: {output}")
    if (
        min(start_row, rows, repeats, iterations, threads) < 1
        or warmup < 0
        or not models
        or not devices
        or not batches
        or min(batches) < 1
        or max(batches) > rows
        or (
            http_rates
            and (
                min(http_rates) <= 0
                or http_duration <= 0
                or not http_batches
                or min(http_batches) < 1
                or max(http_batches) > min(rows, 64)
            )
        )
    ):
        raise ValueError("Require positive counts and rates; batches must fit distinct source rows")
    for device in devices:
        resolve_device(device)
    records = []
    with data.open(encoding="utf-8", newline="") as source:
        for fields in islice(
            csv.reader(source, delimiter="\t"), start_row - 1, start_row - 1 + rows
        ):
            if len(fields) != 40 or fields[0] not in {"0", "1"}:
                raise ValueError("Expected labeled Criteo rows with 39 features")
            record = Record([float(v) if v else 0 for v in fields[1:14]], fields[14:])
            record.validate()
            records.append(record)
    if len(records) != rows:
        raise ValueError("Insufficient distinct source rows; no repeated-feature fallback")
    checkpoints = {kind: training / f"ctr_{kind}_cpu.pt" for kind in models}
    hashes = {kind: file_sha256(path) for kind, path in checkpoints.items()}
    if http_rates and "mlp" not in checkpoints:
        raise ValueError("HTTP sweep requires the CPU-trained MLP checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    inputs = {
        "data": str(data),
        "data_sha256": file_sha256(data),
        "source_rows_1_based": [start_row, start_row + rows - 1],
        "records_are_repeated": False,
        "checkpoint_sha256": hashes,
        "batches": list(batches),
        "devices": list(devices),
        "models": list(models),
        "repeats": repeats,
        "iterations": iterations,
        "warmup": warmup,
        "cpu_threads": threads,
        "precision": "float32",
        "http_model": "mlp",
        "http_batches": list(http_batches),
        "http_rates_requests_per_second": list(http_rates),
        "http_trial_seconds": http_duration,
        "http_boundary": (
            "PyTorch raw records, preprocessing, queue, loopback and client scheduling"
        ),
    }
    write_json(output / "inputs.json", inputs)
    write_json(
        output / "local-request-records.json",
        {
            "records": [asdict(record) for record in records[:64]],
        },
    )
    resident = []
    for kind, checkpoint in checkpoints.items():
        reference = Predictor(checkpoint)
        expected = reference.predict(records)
        dense, categories = reference.preprocessor.transform(records)
        del reference
        for device in devices:
            print(f"Resident sweep: {kind} / {device} / batches {batches}", flush=True)
            predictor = Predictor(checkpoint, device)
            actual = predictor.predict(records)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            trials = {batch: [] for batch in batches}
            for repeat in range(repeats):
                order = list(batches if repeat % 2 == 0 else reversed(batches))
                for measured in benchmark_model(
                    ProbabilityModel(predictor.model),
                    dense,
                    categories,
                    predictor.device,
                    order,
                    iterations,
                    warmup,
                ):
                    trials[measured["batch_size"]].append(measured)
            for batch, measurements in trials.items():
                resident.append(
                    {
                        "model": kind,
                        "device": device,
                        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
                        "checkpoint_sha256": hashes[kind],
                        "batch_size": batch,
                        "max_absolute_error_vs_cpu": float(np.max(np.abs(actual - expected))),
                        "median_p50_ms": statistics.median(row["p50_ms"] for row in measurements),
                        "median_examples_per_second": statistics.median(
                            row["examples_per_second"] for row in measurements
                        ),
                        "min_examples_per_second": min(
                            row["examples_per_second"] for row in measurements
                        ),
                        "max_examples_per_second": max(
                            row["examples_per_second"] for row in measurements
                        ),
                        "trials": measurements,
                    }
                )
            del predictor
            if device == "cuda":
                torch.cuda.empty_cache()
    http = []
    for device in devices:
        for batch in http_batches if http_rates else ():
            for rate in http_rates:
                print(f"HTTP sweep: mlp / {device} / batch {batch} / {rate} req/s", flush=True)
                folder = output / "http" / device / f"batch-{batch}-rate-{rate:g}"
                report = run_workers(
                    checkpoints["mlp"],
                    records[:batch],
                    folder,
                    device=device,
                    base_port=base_port,
                    workers=1,
                    rate=rate,
                    duration=http_duration,
                )
                http.append(
                    {
                        **{key: value for key, value in report.items() if key != "queue_samples"},
                        "model": "mlp",
                        "device": device,
                        "full_local_report": str(folder / "distributed.json"),
                    }
                )
    result = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            **environment(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "input": inputs,
        "resident": resident,
        "http": http,
        "boundaries": [
            "Same CPU-trained weights and source rows on both devices; no synthetic fallback",
            "Resident float32 probability forward plus CUDA sync; excludes input transfers",
            "Three short resident trials are not confidence intervals or kernel profiling",
            "HTTP has one trial per point, not repeated production-capacity certification",
            "Passing the largest offered rate establishes a tested lower bound, not peak capacity",
            "Shared workstation: background applications, clocks and temperatures are uncontrolled",
            "GPU-specific quantization, CUDA graphs and compiled/fused models are not tested",
        ],
        "source_code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "inference_sweep.py",
                "training.py",
                "models.py",
                "distributed.py",
                "loadgen.py",
            )
        },
    }
    if torch.cuda.is_available():
        result["gpu_snapshot_after"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,utilization.gpu,driver_version",
                "--format=csv",
            ],
            text=True,
        ).strip()
    write_json(output / "analysis.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-port", type=int, default=19480)
    args = parser.parse_args()
    run_sweep(args.training, args.data, args.output, base_port=args.base_port)


if __name__ == "__main__":
    main()
