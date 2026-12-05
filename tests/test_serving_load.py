import asyncio
from dataclasses import asdict

import numpy as np
import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from adtech_lab.data import synthetic_dataset, synthetic_records
from adtech_lab.loadgen import response_probabilities, run_load
from adtech_lab.serving import (
    DeadlineError,
    InferenceEngine,
    OverloadedError,
    ServiceSettings,
    UnavailableError,
    create_app,
)


class ConstantPredictor:
    version = "test-only-constant"

    def predict(self, records):
        return np.full(len(records), 0.25)


@pytest.mark.parametrize("batch_size", [1, 8, 32, 64])
def test_api_probabilities_readiness_metrics_and_shapes(batch_size):
    app = create_app(ServiceSettings(), ConstantPredictor())
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        payload = {"records": [asdict(value) for value in synthetic_records(batch_size)]}
        result = client.post("/predict", json=payload)
        assert result.status_code == 200
        assert result.json()["probabilities"] == [0.25] * batch_size
        assert result.json()["queue_ms"] >= 0
        assert client.get("/metrics").json()["completed_inferences"] == 1
        assert client.post("/predict", json={"records": []}).status_code == 422
        too_large = {"records": [payload["records"][0]] * 65}
        assert client.post("/predict", json=too_large).status_code == 422
        payload["records"][0]["dense"] = [1.0]
        assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize(
    "case", ["category-width", "category-number", "record-extra", "request-extra"]
)
def test_invalid_features_do_not_enter_inference_queue(case):
    payload = {"records": [asdict(synthetic_records(1)[0])]}
    if case == "category-width":
        payload["records"][0]["categorical"].pop()
    elif case == "category-number":
        payload["records"][0]["categorical"][0] = 42
    elif case == "record-extra":
        payload["records"][0]["ad_id"] = "not-an-inference-field"
    else:
        payload["unexpected"] = True
    with TestClient(create_app(ServiceSettings(), ConstantPredictor())) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert response.json()["detail"]
        metrics = client.get("/metrics").json()
        assert metrics["received_requests"] == metrics["completed_inferences"] == 0
        assert metrics["queue_depth"] == 0


def test_trained_mlp_http_matches_local_checkpoint_all_batches(tmp_path):
    pytest.importorskip("torch")
    from adtech_lab.models import Predictor
    from adtech_lab.training import train_comparison

    training = train_comparison(
        synthetic_dataset(64, 32, 42),
        tmp_path,
        buckets=32,
        models=("mlp",),
        embedding_dim=4,
        epochs=1,
        batch_size=32,
        threads=1,
        iterations=1,
        warmup=0,
    )
    checkpoint = training["runs"][0]["checkpoint"]
    predictor = Predictor(checkpoint)
    with TestClient(create_app(ServiceSettings(checkpoint=checkpoint))) as client:
        for batch in (1, 8, 32, 64):
            records = synthetic_records(batch)
            records[0].categorical[:2] = [None, ""]
            records[0].dense[0] = -3.0
            response = client.post(
                "/predict", json={"records": [asdict(record) for record in records]}
            )
            assert response.status_code == 200
            body = response.json()
            np.testing.assert_allclose(
                response_probabilities(body, "torch", batch),
                predictor.predict(records),
                rtol=1e-6,
                atol=1e-7,
            )
            assert body["model_version"] == predictor.version
            assert body["queue_ms"] >= 0 and body["service_ms"] > 0
        metrics = client.get("/metrics").json()
        assert metrics["received_requests"] == metrics["completed_inferences"] == 4
        assert metrics["inference_errors"] == 0


def test_bounded_queue_and_deadlines():
    async def scenario():
        records = synthetic_records(1)
        engine = InferenceEngine(
            ConstantPredictor(), ServiceSettings(max_queue=1, delay_ms=100, timeout_ms=30)
        )
        await engine.start()
        try:
            first = asyncio.create_task(engine.submit(records))
            await asyncio.sleep(0.01)
            second = asyncio.create_task(engine.submit(records))
            await asyncio.sleep(0)
            with pytest.raises(OverloadedError):
                await engine.submit(records)
            for task in (first, second):
                with pytest.raises(DeadlineError):
                    await task
            await asyncio.sleep(0.12)
            metrics = engine.metrics()
            assert metrics["queue_rejections"] == 1
            assert metrics["deadline_timeouts"] == 2
            assert metrics["queue_depth"] == 0
            assert metrics["completed_inferences"] == 1
        finally:
            await engine.close()

    asyncio.run(scenario())


def test_model_error_is_not_success():
    async def scenario():
        engine = InferenceEngine(ConstantPredictor(), ServiceSettings(fail_every=1))
        await engine.start()
        try:
            with pytest.raises(UnavailableError, match="Injected"):
                await engine.submit(synthetic_records(1))
            assert engine.metrics()["inference_errors"] == 1
        finally:
            await engine.close()

    asyncio.run(scenario())


def test_open_loop_error_accounting():
    async def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, json={"queue_depth": 0})
        if request.url.host == "bad":
            return httpx.Response(503, json={"detail": "injected"})
        return httpx.Response(200, json={"probabilities": [0.25]})

    report = asyncio.run(
        run_load(
            ["http://good", "http://bad"],
            duration=0.12,
            rate=100,
            concurrency=4,
            policy="round-robin",
            circuit_failures=0,
            transport=httpx.MockTransport(handler),
        )
    )
    assert report["offered_requests"] == 12
    assert report["outcomes"] == {"ok": 6, "http_503": 6}
    assert report["success_latency"]["samples"] == 6
    assert report["attempted_http_latency"]["samples"] == 12
    assert report["wall_seconds_including_drain"] >= 0.12
    within_slo = report["successful_requests_within_slo"]
    assert 0 <= within_slo <= 6
    assert report["fraction_offered_successful_within_slo"] == within_slo / 12
    assert report["slo_goodput_requests_per_second"] == pytest.approx(
        within_slo / report["wall_seconds_including_drain"]
    )
    assert report["response_samples"] == {"http://good": {"probabilities": [0.25]}}
    assert report["fault_injection"] is None


def test_client_admission_drops_are_counted():
    async def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, json={"queue_depth": 0})
        await asyncio.sleep(0.06)
        return httpx.Response(200, json={"probabilities": [0.25]})

    report = asyncio.run(
        run_load(
            ["http://slow"],
            duration=0.08,
            rate=200,
            concurrency=1,
            transport=httpx.MockTransport(handler),
        )
    )
    assert report["offered_requests"] == 16
    assert report["outcomes"]["client_admission_drop"] > 0
    assert sum(report["outcomes"].values()) == 16


def test_circuit_open_drops_are_not_hidden():
    async def handler(request):
        return httpx.Response(503, json={"detail": "injected"})

    report = asyncio.run(
        run_load(
            ["http://bad"],
            duration=0.06,
            rate=100,
            circuit_failures=1,
            transport=httpx.MockTransport(handler),
        )
    )
    assert report["outcomes"]["circuit_open_drop"] > 0
    assert report["fraction_offered_successful_within_slo"] == 0
    assert report["successful_requests_within_slo"] == 0
    assert report["response_samples"] == {}
    assert report["success_latency"]["p99_ms"] is None


def test_triton_response_validation():
    payload = {"outputs": [{"name": "probabilities", "shape": [2, 1], "data": [0.1, 0.3]}]}
    np.testing.assert_allclose(response_probabilities(payload, "triton", 2), [0.1, 0.3])
    with pytest.raises(ValueError, match="shape"):
        response_probabilities(payload, "triton", 1)
