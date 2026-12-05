import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "recordings" / "rtx4090-20261124"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("evidence", [EVIDENCE, ROOT / "recordings" / "rtx4090-20261204"])
def test_gpu_publication_integrity_and_limited_feature_examples(evidence):
    manifest = read(evidence / "manifest.json")
    for relative, expected in manifest["files_sha256"].items():
        assert hashlib.sha256((evidence / relative).read_bytes()).hexdigest() == expected
    assert len(list(evidence.glob("*/*/inputs.json"))) == 16
    assert len(list(evidence.glob("*/*/outputs.json"))) == 16
    for device in ("cpu", "cuda"):
        inputs = read(evidence / device / "lab1" / "inputs.json")
        assert len(inputs["examples"]) == 3
        assert inputs["attribution"]["license"] == "CC-BY-NC-SA-4.0"
        assert inputs["source"]["rows"] == 100000
    forbidden = {".pt", ".onnx", ".faiss", ".npy", ".db", ".bin"}
    assert not [path for path in evidence.rglob("*") if path.suffix in forbidden]


@pytest.mark.parametrize("evidence", [EVIDENCE, ROOT / "recordings" / "rtx4090-20261204"])
def test_recorded_cuda_execution_same_weights_and_worker_cleanup(evidence):
    cpu = read(evidence / "cpu" / "lab5" / "outputs.json")
    cuda = read(evidence / "cuda" / "lab5" / "outputs.json")
    assert cpu["checkpoint_sha256"] == cuda["checkpoint_sha256"]
    assert cuda["onnxruntime_provider"] == "CUDAExecutionProvider"
    assert cuda["onnxruntime_executed_provider_events"]["CUDAExecutionProvider"] > 0
    assert all(row["cuda_peak_allocated_bytes"] > 0 for row in cuda["torch_probability_forward"])
    for device in ("cpu", "cuda"):
        training = read(evidence / device / "lab1" / "outputs.json")
        assert len(training["runs"]) == 3
        assert all(run["device"] == device for run in training["runs"])
        retrieval = read(evidence / device / "lab2" / "outputs.json")
        ranking = read(evidence / device / "lab3" / "outputs.json")
        assert (
            ranking["retrieval_candidate_indices_0_based"]
            == (retrieval["runs"]["hnsw-256"]["first_user_candidates"])
        )
        workers = read(evidence / device / "lab7" / "outputs.json")
        assert len(workers["scenarios"]) == 8
        for scenario in workers["scenarios"].values():
            assert scenario["cleanup"]["all_owned_processes_stopped"]
            assert scenario["response_sample_parity_verified"]
        for name in ("killed-no-breaker", "killed-breaker"):
            assert workers["scenarios"][name]["experiment"]["signalled_worker_0_pids"]


def test_refreshed_sweep_preserves_parity_and_cleans_up_http_workers():
    sweep = read(ROOT / "recordings" / "rtx4090-20261204" / "inference-sweep" / "outputs.json")
    paired = {}
    for row in sweep["resident"]:
        paired.setdefault((row["model"], row["batch_size"]), {})[row["device"]] = row
        assert row["checkpoint_sha256"] == sweep["input"]["checkpoint_sha256"][row["model"]]
        assert row["max_absolute_error_vs_cpu"] < 1e-4
        assert row["median_examples_per_second"] > 0
        assert all(trial["examples_per_second"] > 0 for trial in row["trials"])
    assert paired
    for devices in paired.values():
        assert devices["cpu"]["checkpoint_sha256"] == devices["cuda"]["checkpoint_sha256"]
    assert max(batch for _, batch in paired) > 64
    assert sweep["input"]["records_are_repeated"] is False
    assert sweep["http"]
    for row in sweep["http"]:
        assert row["checkpoint_sha256"] == sweep["input"]["checkpoint_sha256"]["mlp"]
        assert row["response_sample_parity_verified"]
        assert row["cleanup"]["all_owned_processes_stopped"]
        assert sum(row["outcomes"].values()) == row["offered_requests"]
        assert "queue_samples" not in row
