from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass

import httpx
import numpy as np

from adtech_lab.common import environment, latency_summary, positive
from adtech_lab.data import Record, synthetic_records


def request_payload(
    batch_size: int,
    protocol: str,
    checkpoint: str | None = None,
    *,
    records: list[Record] | None = None,
) -> dict:
    if not 1 <= batch_size <= 64:
        raise ValueError("Batch sizes must be in [1,64]")
    if records is None:
        records = synthetic_records(batch_size)
    if len(records) != batch_size:
        raise ValueError("Supplied records must match the requested batch size")
    for record in records:
        record.validate()
    if protocol == "torch":
        return {"records": [asdict(record) for record in records]}
    if protocol != "triton" or checkpoint is None:
        raise ValueError("Triton requests require --checkpoint for the exact feature preprocessing")
    from adtech_lab.models import Predictor

    predictor = Predictor(checkpoint)
    dense, categorical = predictor.preprocessor.transform(records)
    return {
        "inputs": [
            {
                "name": "dense",
                "shape": [batch_size, 13],
                "datatype": "FP32",
                "data": dense.tolist(),
            },
            {
                "name": "categorical",
                "shape": [batch_size, 26],
                "datatype": "INT64",
                "data": categorical.tolist(),
            },
        ],
        "outputs": [{"name": "probabilities"}],
    }


def response_probabilities(payload: dict, protocol: str, batch_size: int) -> np.ndarray:
    if protocol == "torch":
        values = payload["probabilities"]
    else:
        matches = [item for item in payload["outputs"] if item["name"] == "probabilities"]
        if len(matches) != 1 or matches[0]["shape"] != [batch_size, 1]:
            raise ValueError("Unexpected Triton output shape/name")
        values = matches[0]["data"]
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if (
        array.shape != (batch_size,)
        or not np.isfinite(array).all()
        or ((array < 0) | (array > 1)).any()
    ):
        raise ValueError("Response did not contain the expected finite probabilities")
    return array


@dataclass
class WorkerState:
    url: str
    inflight: int = 0
    sent: int = 0
    succeeded: int = 0
    failed: int = 0
    consecutive_failures: int = 0
    unavailable_until: float = 0
    circuit_opens: int = 0


async def sleep_until(deadline: float) -> None:
    # Event-loop timers can wake early on coarse-clock platforms such as Windows.
    while (remaining := deadline - time.perf_counter()) > 0:
        await asyncio.sleep(remaining)


async def run_load(
    urls: list[str],
    *,
    batch_size: int = 1,
    duration: float = 10,
    rate: float = 100,
    concurrency: int = 64,
    timeout: float = 1,
    slo_ms: float = 100,
    policy: str = "least-loaded",
    circuit_failures: int = 3,
    circuit_cooldown: float = 2,
    protocol: str = "torch",
    model_name: str = "ctr_onnx",
    checkpoint: str | None = None,
    fault_after: float | None = None,
    fault: Callable[[], None] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    records: list[Record] | None = None,
) -> dict:
    for name, value in [
        ("duration", duration),
        ("rate", rate),
        ("timeout", timeout),
        ("slo_ms", slo_ms),
        ("circuit_cooldown", circuit_cooldown),
    ]:
        positive(value, name)
    if not urls or concurrency < 1 or circuit_failures < 0:
        raise ValueError(
            "Require endpoints, positive concurrency and non-negative circuit_failures"
        )
    if len(set(url.rstrip("/") for url in urls)) != len(urls):
        raise ValueError("Worker URLs must be unique")
    if policy not in {"round-robin", "least-loaded"}:
        raise ValueError("Unsupported load balancing policy")
    if fault_after is not None and not 0 <= fault_after < duration:
        raise ValueError("Fault time must be within the measured duration")
    payload = request_payload(batch_size, protocol, checkpoint, records=records)
    path = "/predict" if protocol == "torch" else f"/v2/models/{model_name}/infer"
    workers = [WorkerState(url.rstrip("/")) for url in urls]
    outcomes: Counter = Counter()
    successful_latencies: list[float] = []
    attempted_latencies: list[float] = []
    failure_samples: list[dict] = []
    response_samples: dict[str, dict] = {}
    fault_injection = None
    queue_samples: list[dict] = []
    unexpected_errors: list[Exception] = []
    pending: set[asyncio.Task] = set()
    within_slo = 0
    cursor = 0
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with (
        httpx.AsyncClient(timeout=timeout, limits=limits, transport=transport) as client,
        httpx.AsyncClient(timeout=min(timeout, 0.5), transport=transport) as monitor_client,
    ):
        started = time.perf_counter()

        async def invoke(worker: WorkerState, scheduled: float) -> None:
            nonlocal within_slo
            status = "ok"
            detail = None
            try:
                response = await client.post(worker.url + path, json=payload)
                if response.status_code != 200:
                    status = f"http_{response.status_code}"
                    detail = response.text[:200]
                else:
                    body = response.json()
                    response_probabilities(body, protocol, batch_size)
                    if worker.url not in response_samples:
                        response_samples[worker.url] = body
            except httpx.TimeoutException as error:
                status, detail = "timeout", str(error)
            except httpx.RequestError as error:
                status, detail = "transport_error", str(error)
            except (ValueError, KeyError, TypeError) as error:
                status, detail = "invalid_response", str(error)
            finally:
                worker.inflight -= 1
            latency = time.perf_counter() - scheduled
            attempted_latencies.append(latency)
            outcomes[status] += 1
            if status == "ok":
                worker.succeeded += 1
                worker.consecutive_failures = 0
                successful_latencies.append(latency)
                within_slo += latency * 1000 <= slo_ms
            else:
                worker.failed += 1
                worker.consecutive_failures += 1
                if circuit_failures and worker.consecutive_failures >= circuit_failures:
                    worker.unavailable_until = time.perf_counter() + circuit_cooldown
                    worker.consecutive_failures = 0
                    worker.circuit_opens += 1
                if len(failure_samples) < 8:
                    failure_samples.append(
                        {"worker": worker.url, "status": status, "detail": detail}
                    )

        async def monitor() -> None:
            while True:
                sample = {"elapsed_seconds": time.perf_counter() - started, "workers": {}}
                for worker in workers:
                    try:
                        response = await monitor_client.get(worker.url + "/metrics")
                        response.raise_for_status()
                        sample["workers"][worker.url] = response.json()
                    except (httpx.HTTPError, ValueError) as error:
                        sample["workers"][worker.url] = {"monitor_error": str(error)}
                queue_samples.append(sample)
                await asyncio.sleep(0.1)

        async def inject_fault() -> None:
            nonlocal fault_injection
            if fault is not None and fault_after is not None:
                await sleep_until(started + fault_after)
                fault_injection = {
                    "requested_after_seconds": fault_after,
                    "invoked_at_elapsed_seconds": time.perf_counter() - started,
                }
                fault()

        def finished(task: asyncio.Task) -> None:
            pending.discard(task)
            if not task.cancelled() and task.exception() is not None:
                unexpected_errors.append(task.exception())

        monitor_task = asyncio.create_task(monitor()) if protocol == "torch" else None
        fault_task = asyncio.create_task(inject_fault())
        try:
            for index in range(math.ceil(duration * rate)):
                scheduled = started + index / rate
                await sleep_until(scheduled)
                if len(pending) >= concurrency:
                    outcomes["client_admission_drop"] += 1
                    continue
                now = time.perf_counter()
                rotated = workers[cursor:] + workers[:cursor]
                available = [worker for worker in rotated if worker.unavailable_until <= now]
                cursor = (cursor + 1) % len(workers)
                if not available:
                    outcomes["circuit_open_drop"] += 1
                    continue
                worker = (
                    available[0]
                    if policy == "round-robin"
                    else min(available, key=lambda candidate: candidate.inflight)
                )
                worker.inflight += 1
                worker.sent += 1
                task = asyncio.create_task(invoke(worker, scheduled))
                pending.add(task)
                task.add_done_callback(finished)
            # Include the full arrival window, even for a low rate with only one request.
            await sleep_until(started + duration)
            if pending:
                await asyncio.gather(*pending)
            elapsed = time.perf_counter() - started
            if unexpected_errors:
                raise ExceptionGroup("Load generation task failed", unexpected_errors)
        finally:
            for task in list(pending):
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in (monitor_task, fault_task):
                if task is not None:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
    offered = sum(outcomes.values())
    return {
        "environment": environment(),
        "protocol": protocol,
        "batch_size": batch_size,
        "request_source": "provided_records"
        if records is not None
        else "synthetic_records_seed_42",
        "request_payload_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "policy": policy,
        "arrival_rate_requests_per_second": rate,
        "arrival_window_seconds": duration,
        "wall_seconds_including_drain": elapsed,
        "max_client_inflight": concurrency,
        "offered_requests": offered,
        "outcomes": dict(outcomes),
        "successful_requests_per_second": outcomes["ok"] / elapsed,
        "successful_examples_per_second": outcomes["ok"] * batch_size / elapsed,
        "slo_ms": slo_ms,
        "successful_requests_within_slo": within_slo,
        "slo_goodput_requests_per_second": within_slo / elapsed,
        "fraction_offered_successful_within_slo": within_slo / offered,
        "success_latency": latency_summary(successful_latencies),
        "attempted_http_latency": latency_summary(attempted_latencies),
        "latency_boundary": "scheduled arrival to validated response/error, including client delay",
        "payload_preparation": (
            "raw records prepared once; server preprocesses"
            if protocol == "torch"
            else "features preprocessed once outside timing"
        ),
        "workers": [
            {
                "url": worker.url,
                "sent": worker.sent,
                "succeeded": worker.succeeded,
                "failed": worker.failed,
                "circuit_opens": worker.circuit_opens,
            }
            for worker in workers
        ],
        "queue_samples": queue_samples,
        "failure_samples": failure_samples,
        "response_samples": response_samples,
        "fault_injection": fault_injection,
        "notes": [
            "Fixed-rate arrivals; admission/circuit drops count against availability",
            "Successful-only p99 is not availability; inspect outcomes and SLO goodput together",
            "Queue depths are sampled; lifetime peaks may include earlier benchmark runs",
            "HTTP client load balancing is a lab substitute for a production gateway",
        ],
    }


async def check_triton_parity(
    url: str, checkpoint: str, model_name: str, atol: float = 1e-4, rtol: float = 1e-3
) -> dict:
    from adtech_lab.models import Predictor

    predictor = Predictor(checkpoint)
    results = []
    async with httpx.AsyncClient(timeout=30) as client:
        for batch in (1, 8, 32, 64):
            payload = request_payload(batch, "triton", checkpoint)
            response = await client.post(
                f"{url.rstrip('/')}/v2/models/{model_name}/infer", json=payload
            )
            response.raise_for_status()
            actual = response_probabilities(response.json(), "triton", batch)
            expected = predictor.predict(synthetic_records(batch))
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            results.append(
                {
                    "batch_size": batch,
                    "max_absolute_error": float(np.max(np.abs(actual - expected))),
                }
            )
    return {"model": model_name, "atol": atol, "rtol": rtol, "parity": results}
