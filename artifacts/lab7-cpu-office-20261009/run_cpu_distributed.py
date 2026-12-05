"""Run bounded, same-host CPU worker experiments without retraining the model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from adtech_lab.common import environment, read_json, write_json
from adtech_lab.data import Record
from adtech_lab.loadgen import request_payload, response_probabilities
from adtech_lab.models import Predictor

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).resolve().parent
SOURCE_MODEL = ROOT / "artifacts" / "lab5-cpu-office-20261009" / "checkpoint" / "ctr_mlp_cpu.pt"
EXPECTED_MODEL_SHA256 = "c8c7bfc3701f6bd4317ed44cbeac0707d80b1c7d0c3d3cde1ccf28bdedf77cbb"
SCENARIOS = [
    ("01-one-healthy", "One healthy / 100", 1, 100, "least-loaded", 0, 0, False),
    ("02-two-healthy", "Two healthy / 100", 2, 100, "least-loaded", 0, 0, False),
    ("03-one-high-load", "One healthy / 600", 1, 600, "least-loaded", 0, 0, False),
    ("04-two-high-load", "Two healthy / 600", 2, 600, "least-loaded", 0, 0, False),
    ("05-slow-round-robin", "Slow / round-robin", 2, 100, "round-robin", 200, 0, False),
    ("06-slow-least-loaded", "Slow / least-loaded", 2, 100, "least-loaded", 200, 0, False),
    ("07-killed-no-circuit", "Killed / no circuit", 2, 100, "round-robin", 0, 0, True),
    ("08-killed-circuit", "Killed / circuit", 2, 100, "round-robin", 0, 3, True),
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def fingerprint(paths: list[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def queue_evidence(report: dict) -> list[dict]:
    evidence = []
    for lifecycle in report["worker_lifecycle"]:
        url = lifecycle["url"]
        observations = [
            (sample["elapsed_seconds"], sample["workers"][url])
            for sample in report["queue_samples"]
        ]
        valid = [metrics for _, metrics in observations if "monitor_error" not in metrics]
        errors = [elapsed for elapsed, metrics in observations if "monitor_error" in metrics]
        after = lifecycle["metrics_after_load"]
        observed = valid + ([] if "monitor_error" in after else [after])
        require(bool(observed), f"No worker metrics captured for {url}")
        evidence.append(
            {
                "url": url,
                "valid_monitor_samples": len(valid),
                "monitor_errors": len(errors),
                "first_monitor_error_sample_started_seconds": min(errors) if errors else None,
                "sampled_peak_queue_depth": max(
                    (metrics["queue_depth"] for metrics in valid), default=None
                ),
                "largest_reported_lifetime_queue_peak": max(
                    metrics["lifetime_max_queue_depth"] for metrics in observed
                ),
                "largest_reported_deadline_timeouts": max(
                    metrics["deadline_timeouts"] for metrics in observed
                ),
                "largest_reported_queue_rejections": max(
                    metrics["queue_rejections"] for metrics in observed
                ),
                "ready_after_load": after.get("ready"),
                "final_snapshot": after,
                "peak_boundary": (
                    "Largest cumulative peak seen before loss of contact; a lower bound"
                    if "monitor_error" in after
                    else "Final cumulative peak for this fresh worker; not just sampled depth"
                ),
            }
        )
    return evidence


def validate_report(report: dict, expected: np.ndarray, parameters: dict) -> None:
    offered = math.ceil(parameters["duration"] * parameters["rate"])
    outcomes = report["outcomes"]
    successful = outcomes.get("ok", 0)
    sent = sum(worker["sent"] for worker in report["workers"])
    dropped = outcomes.get("client_admission_drop", 0) + outcomes.get("circuit_open_drop", 0)
    require(report["offered_requests"] == sum(outcomes.values()) == offered, "Lost arrivals")
    require(sent + dropped == offered, "Attempt/drop accounting differs")
    require(
        sum(worker["succeeded"] for worker in report["workers"]) == successful, "Lost successes"
    )
    require(
        sum(worker["failed"] for worker in report["workers"]) == sent - successful,
        "Worker failure accounting differs",
    )
    require(report["success_latency"]["samples"] == successful, "Wrong success sample count")
    require(report["attempted_http_latency"]["samples"] == sent, "Wrong HTTP sample count")
    require(
        report["wall_seconds_including_drain"] >= parameters["duration"], "Missing arrival time"
    )
    good = report["successful_requests_within_slo"]
    require(0 <= good <= successful, "Invalid on-time count")
    require(
        math.isclose(
            report["slo_goodput_requests_per_second"],
            good / report["wall_seconds_including_drain"],
        ),
        "Goodput denominator differs",
    )
    for worker in report["workers"]:
        if worker["succeeded"]:
            sample = report["response_samples"][worker["url"]]
            np.testing.assert_allclose(
                response_probabilities(sample, "torch", 1), expected, rtol=1e-6, atol=1e-7
            )
            require(sample["model_version"] == SOURCE_MODEL.name, "Wrong model version")
    for worker, tree in zip(
        report["worker_lifecycle"], report["cleanup"]["owned_process_trees"], strict=True
    ):
        require(worker["server_pid"] in tree, "Unowned interpreter passed readiness")
        require(worker["metrics_before_load"]["received_requests"] == 0, "Unexpected startup load")
    require(report["cleanup"]["all_owned_processes_stopped"], "Owned workers remain alive")
    if parameters.get("kill_worker_after") is not None:
        require(
            report["experiment"]["server_pids"][0]
            in report["experiment"]["signalled_worker_0_pids"],
            "Fault did not target the owned serving interpreter",
        )
        require(report["fault_injection"] is not None, "Fault was not invoked")
        require(
            "monitor_error" in report["worker_lifecycle"][0]["metrics_after_load"],
            "Terminated worker still answered",
        )
        require(
            report["worker_lifecycle"][1]["metrics_after_load"]["ready"], "Survivor is not ready"
        )
    for index in range(parameters["workers"]):
        with socket.socket() as probe:
            probe.settimeout(0.25)
            require(
                probe.connect_ex(("127.0.0.1", parameters["base_port"] + index)) != 0,
                "An experiment listener remains after cleanup",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--base-port", type=int, default=8620)
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration < 2:
        parser.error("--duration must be finite and at least 2 seconds")
    if not 1024 <= args.base_port <= 65520:
        parser.error("--base-port must leave room for sixteen unprivileged ports")
    output = args.output.resolve()
    if output.exists() and any(
        item.resolve() != Path(__file__).resolve() for item in output.iterdir()
    ):
        raise FileExistsError(f"Refusing to overwrite recorded results: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    source_paths = [
        ROOT / "src" / "adtech_lab" / f"{name}.py"
        for name in ("distributed", "loadgen", "serving", "models", "data", "common", "cli")
    ] + [ROOT / "pyproject.toml", Path(__file__).resolve()]
    previous_paths = [
        SOURCE_MODEL,
        ROOT / "artifacts" / "lab5-cpu-office-20261009" / "run_cpu_serving.py",
        ROOT / "artifacts" / "lab6-cpu-office-20261009" / "analysis.json",
        ROOT / "artifacts" / "lab6-cpu-office-20261009" / "events.json",
        ROOT / "artifacts" / "lab6-cpu-office-20261009" / "feedback.sqlite",
    ]
    sources_before = fingerprint(source_paths)
    previous_before = fingerprint(previous_paths)
    require(
        previous_before[str(SOURCE_MODEL.relative_to(ROOT))] == EXPECTED_MODEL_SHA256,
        "The expected Lab 5 checkpoint has changed",
    )
    checkpoint = output / "checkpoint" / SOURCE_MODEL.name
    checkpoint.parent.mkdir()
    shutil.copy2(SOURCE_MODEL, checkpoint)
    torch.set_num_threads(1)
    payload = request_payload(1, "torch")
    expected = Predictor(str(checkpoint)).predict(
        [Record(row["dense"], row["categorical"]) for row in payload["records"]]
    )
    write_json(output / "request-batch-1.json", payload)
    write_json(output / "expected-probabilities.json", {"probabilities": expected.tolist()})
    child_env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    summaries = []
    runs = []
    for index, (name, label, workers, rate, policy, delay, circuit, kill) in enumerate(SCENARIOS):
        directory = output / name
        directory.mkdir()
        parameters = {
            "checkpoint": str(checkpoint),
            "workers": workers,
            "base_port": args.base_port + index * 2,
            "device": "cpu",
            "duration": args.duration,
            "rate": rate,
            "concurrency": 64,
            "batch_size": 1,
            "timeout": 0.5,
            "slo_ms": 100,
            "max_queue": 32,
            "slow_worker_ms": delay,
            "policy": policy,
            "circuit_failures": circuit,
            "output": str(directory),
        }
        if kill:
            parameters["kill_worker_after"] = args.duration * 0.4
        command = [sys.executable, "-m", "adtech_lab", "distributed"]
        for key, value in parameters.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        print(f"Running {name}: {rate} offered req/s for {args.duration:g}s", flush=True)
        run_started = datetime.now(UTC).isoformat()
        completed = subprocess.run(
            command, cwd=ROOT, env=child_env, capture_output=True, text=True, check=False
        )
        (directory / "cli.stdout.json").write_text(completed.stdout, encoding="utf-8")
        (directory / "cli.stderr.log").write_text(completed.stderr, encoding="utf-8")
        require(completed.returncode == 0, f"{name} failed; inspect {directory / 'cli.stderr.log'}")
        report = read_json(directory / "distributed.json")
        validate_report(report, expected, parameters)
        evidence = queue_evidence(report)
        success = report["outcomes"].get("ok", 0)
        timely = report["successful_requests_within_slo"]
        summary = {
            "scenario": name,
            "label": label,
            "workers": workers,
            "offered_rate": rate,
            "offered_requests": report["offered_requests"],
            "successes": success,
            "late_successes": success - timely,
            "unsuccessful_or_dropped": report["offered_requests"] - success,
            "within_slo": timely,
            "successful_qps": report["successful_requests_per_second"],
            "goodput_qps": report["slo_goodput_requests_per_second"],
            "on_time_percent": 100 * report["fraction_offered_successful_within_slo"],
            "mean_ms": report["success_latency"]["mean_ms"],
            "p99_ms": report["success_latency"]["p99_ms"],
            "largest_reported_queue_peak": max(
                worker["largest_reported_lifetime_queue_peak"] for worker in evidence
            ),
            "circuit_opens": sum(worker["circuit_opens"] for worker in report["workers"]),
        }
        summaries.append(summary)
        runs.append(
            {
                "scenario": name,
                "started_utc": run_started,
                "completed_utc": datetime.now(UTC).isoformat(),
                "parameters": parameters,
                "command": command,
                "report": str(Path(name) / "distributed.json"),
                "outcomes": report["outcomes"],
                "workers": report["workers"],
                "queue_evidence": evidence,
                "fault_injection": report["fault_injection"],
            }
        )
        write_json(directory / "queue-evidence.json", evidence)
        print(json.dumps(summary, allow_nan=False), flush=True)
    require(
        fingerprint(source_paths) == sources_before, "Implementation changed during experiments"
    )
    require(fingerprint(previous_paths) == previous_before, "An earlier lab artifact changed")
    require(
        hashlib.sha256(checkpoint.read_bytes()).hexdigest() == EXPECTED_MODEL_SHA256,
        "Copied checkpoint changed",
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    artifacts = {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    analysis = {
        "status": "complete",
        "started_utc": started,
        "completed_utc": datetime.now(UTC).isoformat(),
        "environment": {
            **environment(),
            "packages": {
                name: version(name)
                for name in (
                    "torch",
                    "fastapi",
                    "starlette",
                    "pydantic",
                    "uvicorn",
                    "httpx",
                    "psutil",
                )
            },
            "cuda_available": torch.cuda.is_available(),
        },
        "model_sha256": EXPECTED_MODEL_SHA256,
        "source_model": str(SOURCE_MODEL),
        "copied_model": str(checkpoint),
        "expected_probabilities": expected.tolist(),
        "timely_request_target_percent": 99,
        "summaries": summaries,
        "runs": runs,
        "source_sha256": sources_before,
        "prior_artifact_sha256": previous_before,
        "sources_unchanged_during_run": True,
        "prior_artifacts_unchanged": True,
        "artifact_sha256": artifacts,
        "limitations": [
            "One short trial per scenario, sequential order, no confidence intervals",
            "Fixed 100/600 req/s test points, not a search for maximum SLO-compliant capacity",
            "Client and CPU workers share this Windows desktop; not multi-node or GPU scaling",
            "Same synthetic batch-1 request repeated; no request diversity or batching delay",
            "Injected 200ms async delay is not a diagnosed hardware/CPU/GPU bottleneck",
            "Worker 0 is not restarted; no failback, retries, or cross-host redundancy",
            "No Lab 6 online-feature lookup, retraining, or cloud provisioning",
        ],
    }
    write_json(output / "analysis.json", analysis)
    print(f"COMPLETE: {output / 'analysis.json'}", flush=True)


if __name__ == "__main__":
    main()
