import os
import random
import socket
from contextlib import closing

import pytest

pytest.importorskip("torch")
pytest.importorskip("httpx")
pytest.importorskip("fastapi")
pytest.importorskip("psutil")

from adtech_lab import distributed
from adtech_lab.data import synthetic_dataset, synthetic_records
from adtech_lab.models import Predictor
from adtech_lab.training import train_comparison


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    report = train_comparison(
        synthetic_dataset(64, 32, 42),
        tmp_path_factory.mktemp("distributed-model"),
        buckets=32,
        models=("mlp",),
        embedding_dim=4,
        epochs=1,
        batch_size=32,
        threads=1,
        iterations=1,
        warmup=0,
    )
    return report["runs"][0]["checkpoint"]


@pytest.fixture
def base_port():
    for _ in range(100):
        with closing(socket.socket()) as first, closing(socket.socket()) as second:
            # Avoid the Windows ephemeral range used by readiness client connections.
            port = random.randrange(16000, 24000)
            if os.name == "nt":
                for probe in (first, second):
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                first.bind(("127.0.0.1", port))
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    pytest.fail("Could not find two available adjacent test ports")


def assert_ports_released(port, workers):
    for value in range(port, port + workers):
        with closing(socket.socket()) as probe:
            probe.settimeout(0.2)
            assert probe.connect_ex(("127.0.0.1", value)) != 0


@pytest.mark.parametrize("provided", [False, True])
def test_owned_worker_trees_readiness_predictions_and_cleanup(
    checkpoint, tmp_path, base_port, provided
):
    records = synthetic_records(1, seed=918) if provided else None
    report = distributed.distributed_experiment(
        checkpoint,
        str(tmp_path),
        workers=2,
        base_port=base_port,
        duration=0.3,
        rate=10,
        timeout=1,
        policy="round-robin",
        records=records,
    )
    assert report["offered_requests"] == 3
    assert report["outcomes"] == {"ok": 3}
    assert report["cleanup"]["all_owned_processes_stopped"]
    assert len(report["response_samples"]) == 2
    expected = Predictor(checkpoint).predict(records or synthetic_records(1))
    for response in report["response_samples"].values():
        assert response["probabilities"] == pytest.approx(expected.tolist())
    assert report["request_source"] == (
        "provided_records" if provided else "synthetic_records_seed_42"
    )
    for worker, tree in zip(
        report["worker_lifecycle"], report["cleanup"]["owned_process_trees"], strict=True
    ):
        assert worker["server_pid"] in tree
        assert worker["launcher_pid"] in tree
        assert worker["ready_response"]["pid"] == worker["server_pid"]
        assert worker["metrics_before_load"]["received_requests"] == 0
        assert worker["metrics_after_load"]["ready"]
        if os.name == "nt" and len(tree) > 1:
            assert worker["server_pid"] != worker["launcher_pid"]
    assert_ports_released(base_port, 2)


def test_fault_terminates_server_not_just_launcher(checkpoint, tmp_path, base_port):
    report = distributed.distributed_experiment(
        checkpoint,
        str(tmp_path),
        workers=2,
        base_port=base_port,
        duration=1,
        rate=20,
        timeout=0.2,
        policy="round-robin",
        kill_worker_after=0.3,
        circuit_failures=0,
    )
    assert sum(report["outcomes"].values()) == report["offered_requests"] == 20
    assert report["workers"][0]["failed"] > 0
    assert sum(report["outcomes"].get(status, 0) for status in ("transport_error", "timeout")) > 0
    assert report["experiment"]["server_pids"][0] in report["experiment"]["signalled_worker_0_pids"]
    assert report["fault_injection"]["invoked_at_elapsed_seconds"] >= 0.3
    assert "monitor_error" in report["worker_lifecycle"][0]["metrics_after_load"]
    assert report["worker_lifecycle"][1]["metrics_after_load"]["ready"]
    assert report["cleanup"]["all_owned_processes_stopped"]
    assert_ports_released(base_port, 2)


def test_load_failure_still_stops_owned_workers(checkpoint, tmp_path, base_port, monkeypatch):
    async def fail_load(*args, **kwargs):
        raise RuntimeError("Controlled load failure")

    monkeypatch.setattr(distributed, "run_load", fail_load)
    with pytest.raises(RuntimeError, match="Controlled load failure"):
        distributed.distributed_experiment(
            checkpoint,
            str(tmp_path),
            workers=2,
            base_port=base_port,
        )
    assert not (tmp_path / "distributed.json").exists()
    assert_ports_released(base_port, 2)
    for log in tmp_path.glob("worker-*.log"):
        log.unlink()


def test_busy_port_does_not_launch_or_stop_any_process(checkpoint, tmp_path, monkeypatch):
    def unexpected_spawn(*args, **kwargs):
        pytest.fail("An occupied port must be rejected before any worker is launched")

    monkeypatch.setattr(distributed.subprocess, "Popen", unexpected_spawn)
    with closing(socket.socket()) as listener:
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(OSError):
            distributed.distributed_experiment(
                checkpoint,
                str(tmp_path),
                workers=1,
                base_port=port,
            )
        assert listener.getsockname()[1] == port
