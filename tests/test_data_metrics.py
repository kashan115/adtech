import json

import numpy as np
import pytest

from adtech_lab.common import binary_metrics, latency_summary
from adtech_lab.data import (
    Preprocessor,
    Record,
    category_bucket,
    encode_records,
    load_criteo,
    synthetic_dataset,
    synthetic_records,
)


def test_stable_hash_and_missing_bucket():
    assert category_bucket(None, 0, 32) == 0
    assert category_bucket("", 0, 32) == 0
    assert category_bucket("abc", 3, 1024) == category_bucket("abc", 3, 1024)
    assert 1 <= category_bucket("abc", 3, 32) < 32
    with pytest.raises(ValueError):
        category_bucket("abc", 0, 1)


def test_preprocessing_round_trip_and_shared_transform():
    records = synthetic_records(20, seed=8)
    dense, categorical = encode_records(records, 32)
    fitted = Preprocessor.fit(dense[:10], 32)
    restored = Preprocessor(**json.loads(json.dumps(fitted.to_dict())))
    transformed, serving_categories = restored.transform(records)
    np.testing.assert_allclose(transformed, fitted.normalize(dense))
    np.testing.assert_array_equal(categorical, serving_categories)
    np.testing.assert_allclose(fitted.normalize(dense[:10]).mean(axis=0), 0, atol=1e-6)


def test_criteo_parsing_missing_negative_and_limit(tmp_path):
    path = tmp_path / "train.txt"
    row = ["1", "-1", "", *(["2"] * 11), *([""] * 26)]
    path.write_text("\t".join(row) + "\n" + "malformed\n", encoding="utf-8")
    data = load_criteo(path, 1, 32)
    assert data.dense.shape == (1, 13)
    assert data.dense[0, 0] == data.dense[0, 1] == 0
    assert data.categorical.sum() == 0
    assert data.labels.tolist() == [1]
    with pytest.raises(ValueError, match="line 2"):
        load_criteo(path, 2, 32)


@pytest.mark.parametrize("label", ["2", "", "click"])
def test_criteo_invalid_label(tmp_path, label):
    path = tmp_path / "train.txt"
    path.write_text("\t".join([label, *([""] * 39)]), encoding="utf-8")
    with pytest.raises(ValueError, match="label"):
        load_criteo(path, 1, 32)


def test_record_and_schema_validation():
    with pytest.raises(ValueError, match="13 dense"):
        encode_records([Record([1.0], ["a"] * 26)], 32)
    with pytest.raises(ValueError, match="finite"):
        encode_records([Record([float("nan")] * 13, ["a"] * 26)], 32)
    with pytest.raises(ValueError, match="Unsupported"):
        Preprocessor(32, [0.0] * 13, [1.0] * 13, hash_algorithm="python-hash")


def test_synthetic_data_targets_are_explicit():
    ctr = synthetic_dataset(200, 32, 42, "ctr")
    cvr = synthetic_dataset(200, 32, 42, "cvr")
    assert ctr.source == "synthetic_ctr"
    assert cvr.source == "synthetic_cvr"
    assert not np.array_equal(ctr.labels, cvr.labels)


def test_auc_ties_and_single_class():
    perfect = binary_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]))
    assert perfect["roc_auc"] == 1
    tied = binary_metrics(np.array([0, 1]), np.array([0.5, 0.5]))
    assert tied["roc_auc"] == 0.5
    assert tied["log_loss"] == pytest.approx(np.log(2))
    one_class = binary_metrics(np.array([1, 1]), np.array([0.2, 0.3]))
    assert one_class["roc_auc"] is None
    assert one_class["auc_note"] is not None
    with pytest.raises(ValueError):
        binary_metrics(np.array([1]), np.array([1.1]))


def test_percentile_units_and_empty_samples():
    assert latency_summary([])["p99_ms"] is None
    result = latency_summary([0.001, 0.003])
    assert result["p50_ms"] == pytest.approx(2)
    assert result["samples"] == 2
