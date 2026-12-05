from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
import psutil
import torch

from adtech_lab.common import environment, latency_summary, read_json, write_json
from adtech_lab.data import Record, synthetic_records
from adtech_lab.exporting import export_checkpoint
from adtech_lab.loadgen import request_payload, response_probabilities
from adtech_lab.models import Predictor, ProbabilityModel
from adtech_lab.training import benchmark_model

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts" / "lab1-cpu-office-20261009" / "first" / "ctr_mlp_cpu.pt"
BATCHES = (1, 8, 32, 64)
ITERATIONS, WARMUP = 1000, 50
HTTP_DURATION, HTTP_RATE = 10, 100


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark_ort(session: ort.InferenceSession, inputs: dict) -> dict:
    for _ in range(WARMUP):
        session.run(["probabilities"], inputs)
    seconds = []
    started = time.perf_counter()
    for _ in range(ITERATIONS):
        before = time.perf_counter()
        session.run(["probabilities"], inputs)
        seconds.append(time.perf_counter() - before)
    elapsed = time.perf_counter() - started
    return {
        **latency_summary(seconds),
        "batches_per_second": ITERATIONS / elapsed,
        "examples_per_second": ITERATIONS * len(inputs["dense"]) / elapsed,
        "raw_seconds": seconds,
        "boundary": "resident NumPy inputs; ONNX Runtime session.run and output array creation",
    }


def collect_http(output: Path, checkpoint: Path, payloads: dict, expected: dict, port: int) -> dict:
    url = f"http://127.0.0.1:{port}"
    with socket.socket() as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind(("127.0.0.1", port))
    command = [
        sys.executable,
        "-m",
        "adtech_lab",
        "serve",
        "--checkpoint",
        str(checkpoint),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "cpu",
        "--threads",
        "1",
        "--max-queue",
        "32",
        "--timeout-ms",
        "1000",
    ]
    child_env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    startup_started = time.perf_counter()
    with (output / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=log, stderr=log)
        owner = psutil.Process(process.pid)
        owned = {owner.pid: owner}
        try:
            with httpx.Client(base_url=url, timeout=2, trust_env=False) as client:
                deadline = time.perf_counter() + 30
                while True:
                    require(
                        process.poll() is None,
                        f"Server exited during startup; inspect {output / 'server.log'}",
                    )
                    try:
                        ready = client.get("/ready")
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        ready = None
                    if ready is not None and ready.status_code == 200:
                        # A Windows venv launcher starts a separate interpreter process.
                        owned.update((child.pid, child) for child in owner.children(recursive=True))
                        require(ready.json()["pid"] in owned, "Unexpected process owns port")
                        server_process = owned[ready.json()["pid"]]
                        break
                    require(time.perf_counter() < deadline, "Server did not become ready in 30s")
                    time.sleep(0.1)
                startup_seconds = time.perf_counter() - startup_started
                health = client.get("/health")
                health.raise_for_status()
                metrics_start = client.get("/metrics")
                metrics_start.raise_for_status()
                require(metrics_start.json()["completed_inferences"] == 0, "Unexpected traffic")
                samples = []
                for batch in BATCHES:
                    for _ in range(20):
                        before = time.perf_counter()
                        response = client.post("/predict", json=payloads[batch])
                        elapsed_ms = (time.perf_counter() - before) * 1000
                        response.raise_for_status()
                        probabilities = response_probabilities(response.json(), "torch", batch)
                        np.testing.assert_allclose(
                            probabilities, expected[batch], rtol=1e-4, atol=1e-5
                        )
                    body = response.json()
                    write_json(output / "responses" / f"batch-{batch}.json", body)
                    samples.append(
                        {
                            "batch_size": batch,
                            "status_code": response.status_code,
                            "client_elapsed_ms": elapsed_ms,
                            "model_version": body["model_version"],
                            "queue_ms": body["queue_ms"],
                            "service_ms": body["service_ms"],
                            "max_absolute_error_vs_local": float(
                                np.max(np.abs(probabilities - expected[batch]))
                            ),
                        }
                    )
                valid = payloads[1]["records"][0]
                dense_short = copy.deepcopy(valid)
                dense_short["dense"].pop()
                categorical_short = copy.deepcopy(valid)
                categorical_short["categorical"].pop()
                unknown = {**copy.deepcopy(valid), "ad_id": "not-part-of-the-api-schema"}
                invalid = {
                    "empty-batch": {"records": []},
                    "batch-65": {"records": [valid] * 65},
                    "dense-12": {"records": [dense_short]},
                    "categorical-25": {"records": [categorical_short]},
                    "unknown-record-field": {"records": [unknown]},
                }
                errors = []
                before_invalid = client.get("/metrics")
                before_invalid.raise_for_status()
                for name, payload in invalid.items():
                    response = client.post("/predict", json=payload)
                    require(response.status_code == 422, f"{name}: expected schema rejection")
                    errors.append(
                        {
                            "case": name,
                            "status_code": response.status_code,
                            "errors": [
                                {key: detail[key] for key in ("type", "loc", "msg")}
                                for detail in response.json()["detail"]
                            ],
                        }
                    )
                pre_load = client.get("/metrics")
                pre_load.raise_for_status()
                require(
                    pre_load.json()["received_requests"]
                    == before_invalid.json()["received_requests"],
                    "Schema-invalid requests reached the inference queue",
                )
                rss_warm = server_process.memory_info().rss
                write_json(output / "invalid-inputs.json", errors)
                write_json(output / "metrics-before-load.json", pre_load.json())
                load_command = [
                    sys.executable,
                    "-m",
                    "adtech_lab",
                    "load",
                    "--urls",
                    url,
                    "--batch-sizes",
                    *map(str, BATCHES),
                    "--protocol",
                    "torch",
                    "--duration",
                    str(HTTP_DURATION),
                    "--rate",
                    str(HTTP_RATE),
                    "--concurrency",
                    "16",
                    "--timeout",
                    "2",
                    "--slo-ms",
                    "100",
                    "--circuit-failures",
                    "0",
                    "--output",
                    str(output / "torch-http.json"),
                ]
                print(
                    "Measuring HTTP batches 1, 8, 32, 64 at 100 requests/s for 10s each.",
                    flush=True,
                )
                with (
                    (output / "load-cli-output.json").open("w", encoding="utf-8") as stdout,
                    (output / "load-client.log").open("w", encoding="utf-8") as stderr,
                ):
                    subprocess.run(
                        load_command,
                        cwd=ROOT,
                        env=child_env,
                        stdout=stdout,
                        stderr=stderr,
                        check=True,
                    )
                post_load = client.get("/metrics")
                post_load.raise_for_status()
                rss_end = server_process.memory_info().rss
                write_json(output / "metrics-after-load.json", post_load.json())
                reports = read_json(output / "torch-http.json")["benchmarks"]
                for report in reports:
                    require(
                        report["offered_requests"] == HTTP_DURATION * HTTP_RATE,
                        "Unexpected offered-request count",
                    )
                    require(
                        sum(report["outcomes"].values()) == report["offered_requests"],
                        "HTTP outcomes do not account for every offered request",
                    )
                    require(
                        report["success_latency"]["samples"] == report["outcomes"].get("ok", 0),
                        "Success latency count differs from successful responses",
                    )
                return {
                    "server_command": command,
                    "load_command": load_command,
                    "launcher_pid": process.pid,
                    "server_pid": server_process.pid,
                    "owned_process_ids": list(owned),
                    "url_during_measurement": url,
                    "process_start_to_ready_seconds": startup_seconds,
                    "startup_boundary": "one process start; checkpoint/file caches already warmed",
                    "health": health.json(),
                    "ready": ready.json(),
                    "warmup_http_requests_per_batch": 20,
                    "sample_responses": samples,
                    "schema_errors": errors,
                    "server_rss_after_warmup_bytes": rss_warm,
                    "server_rss_after_load_bytes": rss_end,
                    "memory_boundary": "server RSS snapshots; not peak or incremental model memory",
                    "metrics_before_load": pre_load.json(),
                    "metrics_after_load": post_load.json(),
                    "benchmarks": reports,
                }
        finally:
            if owner.is_running():
                owned.update((child.pid, child) for child in owner.children(recursive=True))
            for child in reversed(list(owned.values())):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(list(owned.values()), timeout=10)
            for child in alive:
                child.kill()
            _, alive = psutil.wait_procs(alive, timeout=10)
            process.wait(timeout=10)
            require(not alive, "Task-owned server process tree did not stop")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recorded Lab 5 CPU serving experiment")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE)
    parser.add_argument("--port", type=int, default=8015)
    args = parser.parse_args()
    require(1 <= args.port <= 65535, "Port must be in [1, 65535]")
    output, source = args.output.resolve(), args.checkpoint.resolve()
    output.mkdir(parents=True, exist_ok=True)
    require(
        all(path.resolve() == Path(__file__).resolve() for path in output.iterdir()),
        "Use an empty output directory; recorded results are never overwritten",
    )
    source_hash = sha256(source)
    checkpoint = output / "checkpoint" / source.name
    checkpoint.parent.mkdir()
    shutil.copy2(source, checkpoint)
    torch.set_num_threads(1)
    predictor = Predictor(checkpoint, "cpu")
    require(predictor.metadata["model"] == "mlp" and predictor.target == "ctr", "Require a CTR MLP")
    model = ProbabilityModel(predictor.model).eval()
    print("Exporting the saved FP32 MLP and checking ONNX Runtime CPU parity.", flush=True)
    exported = export_checkpoint(str(checkpoint), str(output / "models"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        exported["onnx_path"], sess_options=options, providers=["CPUExecutionProvider"]
    )
    payloads, expected, local = {}, {}, []
    for batch in BATCHES:
        payload = request_payload(batch, "torch")
        records = [Record(**row) for row in payload["records"]]
        dense, categorical = predictor.preprocessor.transform(records)
        probabilities = predictor.predict(records)
        actual = session.run(["probabilities"], {"dense": dense, "categorical": categorical})[0]
        require(actual.shape == (batch, 1), "Unexpected ONNX output shape")
        np.testing.assert_allclose(actual[:, 0], probabilities, rtol=1e-4, atol=1e-5)
        payloads[batch], expected[batch] = payload, probabilities
        write_json(output / "requests" / f"batch-{batch}.json", payload)
        write_json(
            output / "local-predictions" / f"batch-{batch}.json",
            {"pytorch": probabilities.tolist(), "onnxruntime": actual[:, 0].tolist()},
        )
        torch_result = benchmark_model(
            model, dense, categorical, torch.device("cpu"), [batch], ITERATIONS, WARMUP
        )[0]
        torch_result["boundary"] = (
            "resident tensors; MLP forward plus sigmoid, not raw preprocessing"
        )
        local.append(
            {
                "batch_size": batch,
                "max_absolute_error": float(np.max(np.abs(actual[:, 0] - probabilities))),
                "pytorch": torch_result,
                "onnxruntime": benchmark_ort(session, {"dense": dense, "categorical": categorical}),
            }
        )
    one = [Record(**row) for row in payloads[1]["records"]]
    normalized, hashed = predictor.preprocessor.transform(one)
    trace = {
        "raw": payloads[1]["records"][0],
        "normalized_dense": normalized[0].tolist(),
        "categorical_ids": hashed[0].tolist(),
        "buckets": predictor.preprocessor.buckets,
        "preprocessor": predictor.preprocessor.to_dict(),
        "probability": float(expected[1][0]),
    }
    write_json(output / "preprocessing-trace.json", trace)
    binary_dense, binary_categories = predictor.preprocessor.transform(synthetic_records(64))
    for batch in BATCHES:
        folder = Path(exported["benchmark_input_directory"]) / f"batch-{batch}"
        np.testing.assert_array_equal(
            np.fromfile(folder / "dense.bin", dtype="<f4").reshape(batch, 13), binary_dense[:batch]
        )
        np.testing.assert_array_equal(
            np.fromfile(folder / "categorical.bin", dtype="<i8").reshape(batch, 26),
            binary_categories[:batch],
        )
    parameters = sum(parameter.numel() for parameter in predictor.model.parameters())
    metadata = predictor.metadata
    write_json(output / "cpu-benchmarks.json", {"benchmarks": local})
    del session, predictor, model
    http = collect_http(output, checkpoint, payloads, expected, args.port)
    require(sha256(source) == source_hash == sha256(checkpoint), "Checkpoint bytes changed")
    require(not Path(exported["tensorrt_engine_path"]).exists(), "Unexpected TensorRT engine")
    sources = [
        Path(__file__).resolve(),
        source,
        checkpoint,
        *[
            ROOT / "src" / "adtech_lab" / f"{name}.py"
            for name in (
                "data",
                "models",
                "serving",
                "loadgen",
                "training",
                "exporting",
                "cli",
                "common",
            )
        ],
    ]
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            **environment(),
            "versions": {
                name: version(name)
                for name in (
                    "torch",
                    "numpy",
                    "fastapi",
                    "starlette",
                    "pydantic",
                    "uvicorn",
                    "httpx",
                    "onnx",
                    "onnxruntime",
                    "psutil",
                )
            },
            "torch_threads": 1,
            "cuda_available": torch.cuda.is_available(),
            "onnx_provider": "CPUExecutionProvider",
            "onnx_intra_op_threads": 1,
            "onnx_inter_op_threads": 1,
        },
        "model": {
            "source_checkpoint": str(source),
            "snapshot_checkpoint": str(checkpoint),
            "checkpoint_sha256": source_hash,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "parameters": parameters,
            "metadata": metadata,
        },
        "inputs": {
            "source": "loadgen.request_payload(batch, torch); synthetic_records(batch, seed=42)",
            "repeated_payload_per_batch": True,
            "batch_prefixes_are_not_identical_across_sizes": True,
            "binary_export_fixture": "separate synthetic_records(64, seed=42) prefix cohort",
        },
        "local_iterations": ITERATIONS,
        "local_warmup_iterations": WARMUP,
        "local_benchmarks": local,
        "export": exported,
        "preprocessing_trace": trace,
        "http": http,
        "server_status_after_run": "STOPPED; restart explicitly to use the API",
        "checks": {
            "source_and_snapshot_identical": True,
            "onnx_cpu_parity_all_batches": True,
            "http_parity_all_batches": True,
            "valid_binary_export_inputs": True,
            "schema_rejections_do_not_reach_inference": True,
            "http_outcomes_accounted": True,
        },
        "sha256": {str(path): sha256(path) for path in sources},
    }
    write_json(output / "analysis.json", report)
    print(
        json.dumps(
            {
                "report": str(output / "analysis.json"),
                "parameters": parameters,
                "sample_probability": trace["probability"],
                "http": [
                    {
                        "batch": row["batch_size"],
                        "requests_per_second": row["successful_requests_per_second"],
                        "examples_per_second": row["successful_examples_per_second"],
                        "p99_ms": row["success_latency"]["p99_ms"],
                        "outcomes": row["outcomes"],
                    }
                    for row in http["benchmarks"]
                ],
                "server": report["server_status_after_run"],
                "TensorRT": exported["tensorrt_status"],
                "Triton": exported["triton_status"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
