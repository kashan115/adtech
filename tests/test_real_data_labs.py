import asyncio
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("httpx")

from adtech_lab.common import read_json, write_json
from adtech_lab.criteo_experiment import file_sha256
from adtech_lab.data import load_criteo, synthetic_records
from adtech_lab.loadgen import request_payload, run_load
from adtech_lab.real_data_labs import (
    design,
    prepare,
    rank_real_candidates,
    read_records,
    replay_clicks,
    row_embeddings,
    serve,
    serving_inputs,
    verify_training,
)
from adtech_lab.retrieval import benchmark_retrieval


@pytest.fixture(scope="module")
def recorded_training(tmp_path_factory):
    pytest.importorskip("torch")
    from adtech_lab.training import train_comparison

    root = tmp_path_factory.mktemp("hybrid-fixture")
    data, training = root / "data", root / "training"
    data.mkdir()
    rows = synthetic_records(400, seed=918)
    text = (
        "\n".join(
            "\t".join([str(index % 2), *map(str, row.dense), *row.categorical])
            for index, row in enumerate(rows)
        )
        + "\n"
    )
    (data / "train.txt").write_text(text, encoding="utf-8")
    source = {"sample_sha256": file_sha256(data / "train.txt")}
    write_json(data / "source.json", source)
    result = train_comparison(
        load_criteo(data / "train.txt", 400, 32),
        training,
        buckets=32,
        models=("logistic", "mlp"),
        embedding_dim=4,
        epochs=1,
        iterations=1,
        warmup=0,
        threads=1,
    )
    result.update(source=source, configuration={"rows": 400})
    for run in result["runs"]:
        run["checkpoint_sha256"] = file_sha256(run["checkpoint"])
        run["checkpoint"] = Path(run["checkpoint"]).name
    write_json(training / "analysis.json", result)
    return data, training, result


def test_supplied_retrieval_vectors_are_used_instead_of_generated_features(tmp_path):
    candidates = np.eye(4, dtype=np.float32)
    queries = candidates[[2, 0]]
    result = benchmark_retrieval(
        ads=4,
        users=2,
        dimensions=4,
        k=1,
        queries=2,
        backend="numpy",
        index_kind="flat",
        vectors=(candidates, queries),
        embedding_source="explicit unit-test fixture",
        output_dir=tmp_path,
    )
    assert result["first_user_candidates"] == [2]
    assert result["embedding_source"] == "explicit unit-test fixture"
    np.testing.assert_array_equal(np.load(tmp_path / "ads.npy"), candidates)
    np.testing.assert_array_equal(np.load(tmp_path / "users.npy"), queries)
    for invalid in (candidates * 2, candidates[:, :2], candidates * np.nan):
        with pytest.raises(ValueError, match="shape and unit norm"):
            benchmark_retrieval(
                ads=4,
                users=2,
                dimensions=4,
                k=1,
                queries=2,
                backend="numpy",
                index_kind="flat",
                vectors=(invalid, queries),
            )
    with pytest.raises(ValueError, match="requires supplied vectors"):
        benchmark_retrieval(embedding_source="not allowed to relabel generated vectors")


def test_real_format_row_reader_preserves_features_and_labels(tmp_path):
    row = ["1", "", "-3", *["2"] * 11, "real-token", *[""] * 25]
    path = tmp_path / "rows.tsv"
    path.write_text("\t".join(row) + "\n", encoding="utf-8")
    records, labels = read_records(path)
    assert labels.tolist() == [1]
    assert records[0].dense[:2] == [0, -3]
    assert records[0].categorical == ["real-token"] + [""] * 25
    path.write_text("\t".join(["2", *row[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="binary label"):
        read_records(path)


def test_learned_vectors_and_ranking_preserve_candidate_record_identity(recorded_training):
    from adtech_lab.models import Predictor

    data, training, result = recorded_training
    records, _ = read_records(data / "train.txt")
    logistic = Predictor(training / result["runs"][0]["checkpoint"])
    mlp = Predictor(training / result["runs"][1]["checkpoint"])
    vectors = row_embeddings(mlp, records[:8], chunk_size=3)
    assert vectors.shape == (8, 64)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="MLP"):
        row_embeddings(logistic, records[:8])
    ids = [19, 2, 91]
    report, _ = rank_real_candidates(logistic, records, ids, 42)
    expected = logistic.predict([records[index] for index in ids])
    rows = {row["ad"]["ad_id"]: row for row in report["candidates"]}
    for index, probability in zip(ids, expected, strict=True):
        identity = f"proxy-ad-{index:06d}"
        assert report["candidate_source_rows"][identity] == index + 1
        assert rows[identity]["p_ctr"] == float(probability)
        assert rows[identity]["expected_cpm_usd"] == pytest.approx(
            1000 * probability * rows[identity]["ad"]["bid_usd"]
        )
    assert not report["prediction_source"]["cvr_affects_cpc_order"]
    with pytest.raises(ValueError, match="unique"):
        rank_real_candidates(logistic, records, [1, 1], 42)


def test_click_replay_uses_observed_labels_not_predicted_probabilities(tmp_path):
    result = replay_clicks(np.array([0, 0, 1, 1, 0]), 80001, tmp_path / "feedback", chunk_size=2)
    assert result["totals"] == {
        "impressions": 5,
        "clicks": 2,
        "conversions": 0,
        "feature_keys": 5,
    }
    assert result["event_count"] == result["appended_unique_events"] == 7
    assert result["duplicate_append_insertions"] == 0
    assert result["second_consumer_new_applications"] == 0
    assert not result["after_append_before_consume"]["found"]
    assert result["sample_features"][0]["smoothed_ctr"] == 1 / 11
    assert result["sample_features"][2]["smoothed_ctr"] == 2 / 11
    assert result["consumer_batches"][-1]["backlog"] == 0
    assert result["source_rows_1_based"] == [80001, 80005]


def test_payload_and_open_loop_load_retain_supplied_records():
    httpx = pytest.importorskip("httpx")
    records = synthetic_records(2, seed=918)
    records[0].categorical[0] = None
    payload = request_payload(2, "torch", records=records)
    assert payload == {"records": [asdict(record) for record in records]}
    assert payload != request_payload(2, "torch")
    with pytest.raises(ValueError, match="match"):
        request_payload(1, "torch", records=records)
    received = []

    async def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, json={"queue_depth": 0})
        received.append(json.loads(request.content))
        return httpx.Response(200, json={"probabilities": [0.1, 0.2]})

    report = asyncio.run(
        run_load(
            ["http://fixture"],
            records=records,
            batch_size=2,
            duration=0.03,
            rate=100,
            transport=httpx.MockTransport(handler),
        )
    )
    assert received == [payload] * 3
    assert report["request_source"] == "provided_records"
    expected_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert report["request_payload_sha256"] == expected_hash


def test_export_parity_and_binary_files_use_the_supplied_records(recorded_training, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from adtech_lab.exporting import export_checkpoint
    from adtech_lab.models import Predictor

    data, training, result = recorded_training
    checkpoint = training / result["runs"][0]["checkpoint"]
    records, _ = read_records(data / "train.txt")
    exported = export_checkpoint(str(checkpoint), str(tmp_path / "models"), records=records[-64:])
    dense, categories = Predictor(checkpoint).preprocessor.transform(records[-64:])
    assert exported["benchmark_input_source"] == "provided_records"
    for batch in (1, 8, 32, 64):
        inputs = tmp_path / "benchmark-inputs" / f"batch-{batch}"
        np.testing.assert_array_equal(
            np.fromfile(inputs / "dense.bin", dtype="<f4").reshape(batch, 13),
            dense[:batch],
        )
        np.testing.assert_array_equal(
            np.fromfile(inputs / "categorical.bin", dtype="<i8").reshape(batch, 26),
            categories[:batch],
        )
    with pytest.raises(ValueError, match="cover max_batch"):
        export_checkpoint(str(checkpoint), str(tmp_path / "bad-models"), records=records[:2])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_connected_offline_stages_and_tamper_detection(recorded_training, tmp_path, device):
    pytest.importorskip("faiss")
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware is unavailable")
    data, training, _ = recorded_training
    output = tmp_path / "connected"
    result = prepare(data, training, output, users=12, queries=12, k=8, device=device)
    assert result["source_rows"] == 400
    assert result["request_source_rows_1_based"] == [321, 384]
    assert result["feedback_impressions"] == 80
    assert result["feedback_clicks"] == 40
    assert not result["azure_resource_operations"]
    retrieval = read_json(output / "lab2" / "analysis.json")
    ranking = read_json(output / "lab3" / "analysis.json")
    assert retrieval["embedding_device"] == device
    assert retrieval["search_device"] == "cpu"
    assert ranking["inference_device"] == device
    assert (
        ranking["retrieval_candidate_indices_0_based"]
        == (retrieval["runs"]["hnsw-256"]["first_user_candidates"])
    )
    assert read_json(output / "lab4" / "analysis.json")["cases"]["no-fill"]["winner"] is None
    checkpoint, records = serving_inputs(output, training)
    assert file_sha256(checkpoint) == result["ctr_checkpoint_sha256"]
    assert len(records) == 64
    with pytest.raises(FileExistsError):
        prepare(data, training, output, users=12, queries=12, k=8)
    write_json(output / "local-request-records.json", {"records": []})
    with pytest.raises(ValueError, match="fixture changed"):
        serving_inputs(output, training)
    copied_data = tmp_path / "bad-data"
    copied_data.mkdir()
    (copied_data / "train.txt").write_text("changed", encoding="utf-8")
    write_json(copied_data / "source.json", read_json(data / "source.json"))
    with pytest.raises(ValueError, match="source receipt"):
        verify_training(copied_data, training)


def test_local_design_uses_observed_goodput_but_does_not_claim_gpu_measurements(tmp_path):
    write_json(tmp_path / "lab6" / "analysis.json", {"observed_click_rate": 0.23525})
    write_json(
        tmp_path / "lab7" / "analysis.json",
        {
            "device": "cpu",
            "scenarios": {
                "one-healthy": {
                    "slo_goodput_requests_per_second": 80,
                    "arrival_rate_requests_per_second": 80,
                    "fraction_offered_successful_within_slo": 1,
                }
            },
        },
    )
    result = design(tmp_path)
    replicas = result["replica_arithmetic_exercise"]
    assert replicas["active_replicas"] == 18
    assert replicas["provisioned_replicas"] == 19
    assert replicas["hourly_total_usd"] == pytest.approx(6.9)
    assert result["stream_arithmetic"]["events_per_second"] == 1235.25
    assert result["hypothetical_gpu_calculator"]["provisioned_gpus"] == 9
    assert "assumed, not this CPU run" in result["gpu_input_status"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_serving_records_actual_onnx_provider_and_prediction_parity(
    recorded_training, tmp_path, monkeypatch, device
):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    import torch

    if device == "cuda" and (
        not torch.cuda.is_available() or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        pytest.skip("CUDA PyTorch and ONNX Runtime are required")
    data, training, result = recorded_training
    records, _ = read_records(data / "train.txt")
    write_json(tmp_path / "local-request-records.json", {
        "records": [asdict(record) for record in records[-64:]],
    })
    write_json(tmp_path / "lineage.json", {
        "ctr_checkpoint": result["runs"][0]["checkpoint"],
        "ctr_checkpoint_sha256": result["runs"][0]["checkpoint_sha256"],
        "local_request_file_sha256": file_sha256(tmp_path / "local-request-records.json"),
    })
    monkeypatch.setattr("adtech_lab.real_data_labs.run_workers", lambda *args, **kwargs: {})
    report = serve(tmp_path, training, device=device, base_port=19380, onnx_provider=device)
    provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
    assert report["onnxruntime_provider"] == provider
    assert report["onnxruntime_executed_provider_events"][provider] > 0
    assert len(report[f"onnxruntime_{device}"]) == 4
    assert max(row["max_absolute_error"] for row in report[f"onnxruntime_{device}"]) < 1e-4


def test_missing_requested_onnx_provider_fails_without_creating_evidence(tmp_path, monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="CUDAExecutionProvider is unavailable"):
        serve(tmp_path, tmp_path, device="cpu", base_port=19380, onnx_provider="cuda")
    assert not (tmp_path / "lab5").exists()
