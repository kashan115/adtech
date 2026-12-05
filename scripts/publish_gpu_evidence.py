"""Publish scoped CPU/CUDA evidence without raw datasets, weights or full feature fixtures."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path

import torch

from adtech_lab.common import read_json, write_json
from adtech_lab.criteo_experiment import file_sha256

ATTRIBUTION = {
    "creator": "Criteo",
    "dataset": "Display Advertising Challenge (dac-v1)",
    "source": "https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/",
    "license": "CC-BY-NC-SA-4.0",
    "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "changes": "Three held-out feature examples, aggregates, simulated fields and model outputs",
}


def compact_http(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "queue_samples"}


def publish(root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite published evidence: {output}")
    training = {
        device: read_json(root / f"training-{device}" / "analysis.json")
        for device in ("cpu", "cuda")
    }
    cohorts = {device: read_json(root / device / "analysis.json") for device in training}
    if training["cpu"]["source"]["sample_sha256"] != training["cuda"]["source"]["sample_sha256"]:
        raise ValueError("CPU and CUDA training used different source rows")
    if (
        cohorts["cpu"]["lineage"]["ctr_checkpoint_sha256"]
        != (cohorts["cuda"]["lineage"]["ctr_checkpoint_sha256"])
    ):
        raise ValueError("Inference placement comparison must use identical weights")
    output.mkdir(parents=True, exist_ok=False)
    comparisons = []
    for device, analysis in training.items():
        examples = read_json(root / f"training-{device}" / "examples.json")
        write_json(
            output / device / "lab1" / "inputs.json",
            {
                "attribution": ATTRIBUTION,
                "configuration": analysis["configuration"],
                "source": analysis["source"],
                "split": analysis["split"],
                "examples": examples["examples"],
                "local_full_input": "data\\criteo-" + root.name + "\\train.txt",
            },
        )
        write_json(output / device / "lab1" / "outputs.json", analysis)
        for run in analysis["runs"]:
            comparisons.append(
                {
                    "model": run["model"],
                    "device": device,
                    "training_seconds": run["training_seconds"],
                    "holdout_auc": run["holdout"]["roc_auc"],
                    "holdout_log_loss": run["holdout"]["log_loss"],
                    "batch1_p50_ms": run["inference"][0]["p50_ms"],
                    "batch64_p50_ms": run["inference"][-1]["p50_ms"],
                }
            )
        cohort = cohorts[device]
        for number in range(2, 9):
            phase = cohort[f"lab{number}"]
            if number == 2:
                inputs = {
                    "embedding_device": phase["embedding_device"],
                    "search_device": phase["search_device"],
                    "checkpoint_sha256": phase["embedding_checkpoint_sha256"],
                    "dataset": phase["runs"]["flat"]["dataset"],
                    "k": phase["runs"]["flat"]["k"],
                    "embedding_source": phase["runs"]["flat"]["embedding_source"],
                    "query_anchor_source_row": phase["first_query_anchor_source_row_1_based"],
                    "local_full_input": str(root / device / "lab2" / "flat"),
                    "boundary": (
                        "Full vectors/indexes stay local, not included in this specification."
                    ),
                }
            elif number == 3:
                inputs = {
                    "checkpoint_sha256": phase["ctr_checkpoint_sha256"],
                    "candidate_indices_0_based": phase["retrieval_candidate_indices_0_based"],
                    "candidate_source_rows": phase["candidate_source_rows"],
                    "simulated_ads": [row["ad"] for row in phase["candidates"]],
                    "prediction_source": phase["prediction_source"],
                    "boundary": "The input feature rows are selected by these exact source IDs.",
                }
            elif number == 4:
                inputs = {
                    "candidates": cohort["lab3"]["candidates"],
                    "country": "US",
                    "floor_cpm_usd": 0.5,
                    "cases": ["first-price", "second-price", "no-quality", "no-fill"],
                }
            elif number == 5:
                inputs = {
                    "checkpoint_sha256": phase["checkpoint_sha256"],
                    "device": device,
                    "batches": [1, 8, 32, 64],
                    "request_source_rows_1_based": cohort["lineage"]["request_source_rows_1_based"],
                    "request_sha256": cohort["lineage"]["local_request_file_sha256"],
                    "three_record_example": {
                        "records": [row["record"] for row in examples["examples"]]
                    },
                    "local_full_request": str(root / device / "local-request-records.json"),
                    "boundary": (
                        "Three-row example only; measured HTTP batches use "
                        "the local 64-row fixture."
                    ),
                }
                phase = {
                    **phase,
                    "http": {
                        batch: compact_http(report) for batch, report in phase["http"].items()
                    },
                }
            elif number == 6:
                inputs = {
                    "source_rows_1_based": phase["source_rows_1_based"],
                    "event_count": phase["event_count"],
                    "delivery_order": phase["delivery_order"],
                    "sample_events": phase["sample_events"],
                    "duplicate_envelopes": phase["injected_duplicate_envelopes"],
                    "boundary": "Sample events, not the complete historical-label replay log.",
                }
            elif number == 7:
                inputs = {
                    "checkpoint_sha256": phase["checkpoint_sha256"],
                    "device": device,
                    "batch_size": 1,
                    "request": {"records": [examples["examples"][0]["record"]]},
                    "scenarios": {
                        name: {
                            "offered_rate": report["arrival_rate_requests_per_second"],
                            "duration": report["arrival_window_seconds"],
                            "experiment": report["experiment"],
                        }
                        for name, report in phase["scenarios"].items()
                    },
                }
                phase = {
                    **phase,
                    "scenarios": {
                        name: compact_http(report) for name, report in phase["scenarios"].items()
                    },
                }
            else:
                inputs = {
                    "observed_one_worker": phase["observed_one_worker"],
                    "sample_click_rate": cohort["lab6"]["observed_click_rate"],
                    "target_requests_per_second": 1000,
                    "usable_fraction": 0.7,
                    "reserved_replicas": 1,
                    "assumed_worker_hourly_usd": 0.1,
                    "assumed_other_hourly_usd": 5,
                    "hypothetical_gpu_inputs": {
                        "target_qps": 10000,
                        "qps_per_gpu": 2000,
                        "usable_fraction": 0.7,
                        "reserve_gpus": 1,
                        "hourly_usd_per_gpu": 3,
                        "other_hourly_usd": 5,
                        "average_qps": 10000,
                    },
                    "boundary": "Calculator inputs are assumptions, not cloud measurements.",
                }
            write_json(output / device / f"lab{number}" / "inputs.json", inputs)
            write_json(output / device / f"lab{number}" / "outputs.json", phase)
            write_json(root / device / f"lab{number}" / "inputs.json", inputs)
            write_json(root / device / f"lab{number}" / "outputs.json", phase)
    with (output / "training-comparison.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    packages = sorted(
        f"{package.metadata['Name']}=={package.version}"
        for package in distributions()
        if package.metadata["Name"].lower() != "adtech-lab"
    )
    (output / "requirements-windows-gpu.txt").write_text(
        "# Recorded environment; install torch from the cu128 index first.\n"
        + "\n".join(packages)
        + "\n",
        encoding="utf-8",
    )
    sweep = root / "inference-sweep"
    if (sweep / "analysis.json").exists():
        write_json(output / "inference-sweep" / "inputs.json", read_json(sweep / "inputs.json"))
        write_json(output / "inference-sweep" / "outputs.json", read_json(sweep / "analysis.json"))
    source_files = [
        *Path("src").rglob("*.py"),
        *Path("scripts").glob("*.py"),
        *Path("scripts").glob("*.ps1"),
        Path("pyproject.toml"),
    ]
    manifest = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "run_id": root.name,
        "attribution": ATTRIBUTION,
        "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256_at_publication": {str(path): file_sha256(path) for path in source_files},
        "training_source_sha256": training["cpu"]["source"]["sample_sha256"],
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
            ).strip(),
            "cpu": training["cpu"]["environment"]["cpu"],
            "logical_cpus": training["cpu"]["environment"]["logical_cpus"],
        },
        "inference_uses_identical_cpu_trained_checkpoint": True,
        "training_comparison_uses_separately_trained_cpu_cuda_weights": True,
        "excluded": [
            "raw dataset",
            "weights",
            "full prediction CSVs",
            "full 64-row feature fixture",
            "FAISS vectors/indexes",
            "SQLite database",
            "worker logs",
            "queue sample series",
        ],
        "not_executed": ["TensorRT", "Triton", "Kafka broker", "Azure operations"],
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        },
    }
    write_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publish(args.root, args.output)
    print(f"Published scoped evidence: {args.output}", file=sys.stdout)
