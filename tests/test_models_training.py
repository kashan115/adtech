import numpy as np
import pytest

torch = pytest.importorskip("torch")

from adtech_lab.data import synthetic_dataset, synthetic_records
from adtech_lab.models import Predictor, make_model, resolve_device
from adtech_lab.ranking import ranking_demo
from adtech_lab.training import train_comparison


@pytest.mark.parametrize("kind", ["logistic", "mlp", "dlrm"])
def test_forward_shape_and_gradients(kind):
    torch.set_num_threads(1)
    model = make_model(kind, 32, 4)
    output = model(torch.randn(8, 13), torch.randint(0, 32, (8, 26)))
    assert output.shape == (8, 1)
    output.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_train_reload_and_batch_reports(tmp_path):
    dataset = synthetic_dataset(128, 32, 42)
    report = train_comparison(
        dataset,
        tmp_path,
        buckets=32,
        embedding_dim=4,
        epochs=1,
        batch_size=32,
        threads=1,
        iterations=3,
        warmup=1,
    )
    assert len(report["runs"]) == 3
    for run in report["runs"]:
        assert run["training_seconds"] > 0
        assert run["holdout"]["examples"] == 26
        assert [row["batch_size"] for row in run["inference"]] == [1, 8, 32, 64]
        predictor = Predictor(run["checkpoint"])
        probabilities = predictor.predict(synthetic_records(8))
        assert probabilities.shape == (8,)
        assert np.isfinite(probabilities).all()
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
        np.testing.assert_array_equal(
            probabilities, Predictor(run["checkpoint"]).predict(synthetic_records(8))
        )


def test_unavailable_cuda_is_not_silently_replaced(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="no CPU fallback"):
        resolve_device("cuda")


def test_ranking_uses_separate_trained_targets_and_preserves_ids(tmp_path):
    checkpoints = {}
    for target, seed in (("ctr", 42), ("cvr", 43)):
        training = train_comparison(
            synthetic_dataset(64, 32, seed, target),
            tmp_path / target,
            buckets=32,
            models=("logistic",),
            epochs=1,
            batch_size=32,
            threads=1,
            iterations=1,
            warmup=0,
            seed=seed,
        )
        checkpoints[target] = training["runs"][0]["checkpoint"]
    ids = [78834, 12315, 39911]
    report = ranking_demo(3, 314159, checkpoints["ctr"], checkpoints["cvr"], ids)
    assert (
        report["prediction_source"]["kind"] == "trained_checkpoints_on_synthetic_candidate_features"
    )
    assert report["candidate_count"] == 3
    assert report["prediction_source"]["ctr"]["target"] == "ctr"
    assert report["prediction_source"]["cvr"]["target"] == "cvr"
    records = synthetic_records(3, 314159)
    ctr = Predictor(checkpoints["ctr"]).predict(records)
    cvr = Predictor(checkpoints["cvr"]).predict(records)
    by_id = {row["ad"]["ad_id"]: row for row in report["candidates"]}
    assert set(by_id) == {f"ad-{ad_id:06d}" for ad_id in ids}
    for index, ad_id in enumerate(ids):
        row = by_id[f"ad-{ad_id:06d}"]
        assert row["p_ctr"] == float(ctr[index])
        assert row["p_cvr_given_click"] == float(cvr[index])
        assert row["expected_cpm_usd"] == pytest.approx(1000 * ctr[index] * row["ad"]["bid_usd"])
        assert row["advertiser_value_per_impression_usd"] == pytest.approx(
            ctr[index] * cvr[index] * 50
        )
    assert report["candidates"] == sorted(
        report["candidates"], key=lambda row: (-row["expected_cpm_usd"], row["ad"]["ad_id"])
    )
    with pytest.raises(ValueError, match="targets"):
        ranking_demo(3, 314159, checkpoints["ctr"], checkpoints["ctr"], ids)
    with pytest.raises(ValueError, match="targets"):
        ranking_demo(3, 314159, checkpoints["cvr"], checkpoints["ctr"], ids)


def test_onnx_export_shape_parity_and_binary_inputs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from adtech_lab.exporting import export_checkpoint

    for kind in ("logistic", "mlp", "dlrm"):
        training = train_comparison(
            synthetic_dataset(64, 32, 42),
            tmp_path / kind,
            buckets=32,
            models=(kind,),
            embedding_dim=4,
            epochs=1,
            batch_size=32,
            threads=1,
            iterations=1,
            warmup=0,
        )
        exported = export_checkpoint(
            training["runs"][0]["checkpoint"], str(tmp_path / kind / "models")
        )
        assert len(exported["onnxruntime_cpu_parity"]) == 4
        assert all(row["max_absolute_error"] < 1e-4 for row in exported["onnxruntime_cpu_parity"])
        inputs = tmp_path / kind / "benchmark-inputs" / "batch-64"
        assert (inputs / "dense.bin").stat().st_size == 64 * 13 * 4
        assert (inputs / "categorical.bin").stat().st_size == 64 * 26 * 8
        assert "NOT BUILT" in exported["tensorrt_status"]
        assert exported["triton_status"] == "NOT STARTED"
        assert not (tmp_path / kind / "models" / "ctr_trt" / "1" / "model.plan").exists()
        predictor = Predictor(training["runs"][0]["checkpoint"])
        dense, categories = predictor.preprocessor.transform(synthetic_records(64))
        for batch in (1, 8, 32, 64):
            folder = inputs.parent / f"batch-{batch}"
            actual_dense = np.fromfile(folder / "dense.bin", dtype="<f4").reshape(batch, 13)
            actual_categories = np.fromfile(folder / "categorical.bin", dtype="<i8").reshape(
                batch, 26
            )
            np.testing.assert_array_equal(actual_dense, dense[:batch])
            np.testing.assert_array_equal(actual_categories, categories[:batch])
            assert actual_categories.min() >= 0
            assert actual_categories.max() < predictor.preprocessor.buckets
