from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import httpx
import psutil

from adtech_lab.common import write_json
from adtech_lab.data import Record
from adtech_lab.loadgen import run_load


def _refresh_owned(owned: dict[int, psutil.Process]) -> None:
    # Windows venv launchers and their server interpreters can have different PIDs.
    for process in list(owned.values()):
        with suppress(psutil.NoSuchProcess):
            if process.is_running():
                owned.update((child.pid, child) for child in process.children(recursive=True))


def _signal_owned(owned: dict[int, psutil.Process]) -> list[int]:
    _refresh_owned(owned)
    signalled = []
    for process in reversed(list(owned.values())):
        with suppress(psutil.NoSuchProcess):
            if process.is_running():
                process.terminate()
                signalled.append(process.pid)
    return signalled


def _stop_owned(processes: list[subprocess.Popen], trees: list[dict[int, psutil.Process]]) -> dict:
    for tree in trees:
        _signal_owned(tree)
    owned = [process for tree in trees for process in tree.values()]
    _, alive = psutil.wait_procs(owned, timeout=10)
    for process in alive:
        with suppress(psutil.NoSuchProcess):
            process.kill()
    _, alive = psutil.wait_procs(alive, timeout=10)
    for process in processes:
        process.wait(timeout=10)
    if alive:
        raise RuntimeError(f"Owned worker processes did not stop: {[p.pid for p in alive]}")
    return {
        "all_owned_processes_stopped": True,
        "owned_process_trees": [list(tree) for tree in trees],
        "launcher_exit_codes": [process.returncode for process in processes],
    }


def _metrics_snapshot(client: httpx.Client, url: str) -> dict:
    try:
        response = client.get(url + "/metrics")
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as error:
        return {"monitor_error": str(error)}


def distributed_experiment(
    checkpoint: str,
    output_dir: str,
    *,
    workers: int = 2,
    base_port: int = 8100,
    device: str = "cpu",
    duration: float = 10,
    rate: float = 100,
    concurrency: int = 64,
    batch_size: int = 1,
    timeout: float = 0.5,
    slo_ms: float = 100,
    queue_size: int = 32,
    slow_worker_ms: float = 0,
    kill_worker_after: float | None = None,
    policy: str = "least-loaded",
    circuit_failures: int = 3,
    records: list[Record] | None = None,
) -> dict:
    if workers < 1 or base_port < 1024 or base_port + workers - 1 > 65535:
        raise ValueError("Require positive workers and an unprivileged, valid port range")
    checkpoint_path = Path(checkpoint).resolve(strict=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for port in range(base_port, base_port + workers):
        with socket.socket() as probe:
            if os.name == "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("127.0.0.1", port))
    processes: list[subprocess.Popen] = []
    trees: list[dict[int, psutil.Process]] = []
    lifecycle = []
    terminated_pids: list[int] = []
    logs = []
    urls = [f"http://127.0.0.1:{base_port + index}" for index in range(workers)]
    try:
        for index in range(workers):
            log = (output / f"worker-{index}.log").open("w", encoding="utf-8")
            logs.append(log)
            command = [
                sys.executable,
                "-m",
                "adtech_lab",
                "serve",
                "--checkpoint",
                str(checkpoint_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(base_port + index),
                "--device",
                device,
                "--threads",
                "1",
                "--max-queue",
                str(queue_size),
                "--timeout-ms",
                str(timeout * 1000),
                "--delay-ms",
                str(slow_worker_ms if index == 0 else 0),
            ]
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            processes.append(process)
            owner = psutil.Process(process.pid)
            trees.append({owner.pid: owner})
        with httpx.Client(timeout=1, trust_env=False) as client:
            for index, (process, url) in enumerate(zip(processes, urls, strict=True)):
                deadline = time.monotonic() + 60
                ready = False
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"Worker {index} exited; inspect {output / f'worker-{index}.log'}"
                        )
                    try:
                        response = client.get(url + "/ready")
                        if response.status_code == 200:
                            _refresh_owned(trees[index])
                            server_pid = response.json().get("pid")
                            server = trees[index].get(server_pid)
                            if server is None or not server.is_running():
                                raise RuntimeError(
                                    f"Worker {index} readiness came from an unowned process"
                                )
                            lifecycle.append(
                                {
                                    "url": url,
                                    "launcher_pid": process.pid,
                                    "server_pid": server_pid,
                                    "ready_response": response.json(),
                                    "server_rss_before_load_bytes": server.memory_info().rss,
                                    "metrics_before_load": _metrics_snapshot(client, url),
                                }
                            )
                            ready = True
                            break
                    except httpx.RequestError:
                        # Connections can fail while the owned worker starts.
                        pass
                    time.sleep(0.1)
                if not ready:
                    raise TimeoutError(f"Worker {index} did not become ready in 60 seconds")

        def terminate_first_worker() -> None:
            terminated_pids.extend(_signal_owned(trees[0]))

        result = asyncio.run(
            run_load(
                urls,
                batch_size=batch_size,
                duration=duration,
                rate=rate,
                concurrency=concurrency,
                timeout=timeout,
                slo_ms=slo_ms,
                policy=policy,
                circuit_failures=circuit_failures,
                fault_after=kill_worker_after,
                fault=terminate_first_worker if kill_worker_after is not None else None,
                records=records,
            )
        )
        result["experiment"] = {
            "workers": workers,
            "device_per_worker": device,
            "slow_worker_index": 0 if slow_worker_ms else None,
            "slow_worker_delay_ms": slow_worker_ms,
            "terminate_worker_0_after_seconds": kill_worker_after,
            "owned_pids": [process.pid for process in processes],
            "server_pids": [worker["server_pid"] for worker in lifecycle],
            "signalled_worker_0_pids": terminated_pids,
            "threads_per_worker": 1,
            "queue_capacity_per_worker": queue_size,
            "server_deadline_ms": timeout * 1000,
            "client_timeout_seconds": timeout,
            "circuit_failures": circuit_failures,
            "circuit_cooldown_seconds": 2,
            "startup_warmup": "One model-only batch-1 inference per worker before readiness",
            "note": "Multiple processes on one machine; not a multi-node/network-scale benchmark",
        }
        with httpx.Client(timeout=0.5, trust_env=False) as client:
            for worker in lifecycle:
                worker["metrics_after_load"] = _metrics_snapshot(client, worker["url"])
        result["worker_lifecycle"] = lifecycle
    finally:
        try:
            cleanup = _stop_owned(processes, trees)
        finally:
            for log in logs:
                log.close()
    result["cleanup"] = cleanup
    write_json(output / "distributed.json", result)
    return result
