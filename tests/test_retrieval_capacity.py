import numpy as np
import pytest

from adtech_lab.capacity import estimate_capacity
from adtech_lab.retrieval import NumpyIndex, benchmark_retrieval, recall_at_k


def test_numpy_neighbors_and_recall():
    index = NumpyIndex(np.eye(4, dtype=np.float32))
    scores, ids = index.search(np.array([[0.8, 0.6, 0, 0]], dtype=np.float32), 2)
    assert ids.tolist() == [[0, 1]]
    np.testing.assert_allclose(scores, [[0.8, 0.6]])
    assert recall_at_k(np.array([[0, 1]]), np.array([[1, 2]])) == 0.5
    with pytest.raises(ValueError):
        index.search(np.zeros((1, 4)), 5)


def test_persisted_retrieval_report(tmp_path):
    result = benchmark_retrieval(
        ads=100,
        users=10,
        dimensions=8,
        queries=4,
        k=5,
        backend="numpy",
        index_kind="flat",
        output_dir=tmp_path,
    )
    assert result["recall_at_k"] == 1
    assert result["evaluated_queries"] == 4
    assert result["single_query"]["samples"] == 4
    assert result["single_query"]["qps"] > 0
    assert result["memory"]["ad_embedding_bytes"] == 100 * 8 * 4
    assert np.load(tmp_path / "users.npy").shape == (10, 8)
    assert (tmp_path / "retrieval.json").is_file()


def test_numpy_does_not_masquerade_as_hnsw():
    with pytest.raises(ValueError, match="only"):
        benchmark_retrieval(backend="numpy", index_kind="hnsw")


def test_faiss_recall_and_memory(tmp_path):
    pytest.importorskip("faiss")
    result = benchmark_retrieval(
        ads=200,
        users=20,
        dimensions=16,
        queries=20,
        k=10,
        neighbors=16,
        ef_search=128,
        threads=1,
        output_dir=tmp_path,
    )
    assert result["recall_at_k"] >= 0.95
    assert result["memory"]["serialized_index_bytes"] > 0
    assert (tmp_path / "ads.faiss").is_file()


def test_capacity_and_cost_units():
    result = estimate_capacity(10_000, 2000, 0.7, 1, 3, 5, 10_000)
    assert result["active_gpus_needed"] == 8
    assert result["provisioned_gpus"] == 9
    assert result["hourly_total_usd"] == 32
    assert result["usd_per_million_successful_requests"] == pytest.approx(32 / 36)
    with pytest.raises(ValueError):
        estimate_capacity(10_000, 2000, 0, 1, 3, 5, 10_000)
    with pytest.raises(ValueError):
        estimate_capacity(10_000, 2000, 0.7, 1, 3, 5, 0)


@pytest.mark.parametrize(
    "target, per_gpu, fraction, reserve, success, active, total, hourly",
    [
        (10_000, 2_000, 0.7, 1, 10_000, 8, 9, 32),
        (10_000, 2_000, 0.7, 0, 10_000, 8, 8, 29),
        (10_000, 2_000, 1.0, 1, 10_000, 5, 6, 23),
        (10_000, 2_000, 0.5, 1, 10_000, 10, 11, 38),
        (20_000, 2_000, 0.7, 1, 10_000, 15, 16, 53),
        (10_000, 2_000, 0.7, 1, 1_000, 8, 9, 32),
        (10_000, 2_000, 0.7, 1, 8_000, 8, 9, 32),
        (10_000, 4_000, 0.7, 1, 10_000, 4, 5, 20),
        (10_000, 2_000, 0.7, 4, 10_000, 8, 12, 41),
        (10_000, 20, 0.7, 1, 10_000, 715, 716, 2_153),
    ],
)
def test_capacity_design_scenarios(
    target, per_gpu, fraction, reserve, success, active, total, hourly
):
    result = estimate_capacity(target, per_gpu, fraction, reserve, 3, 5, success)
    assert result["active_gpus_needed"] == active
    assert result["provisioned_gpus"] == total
    assert result["hourly_total_usd"] == hourly
    assert result["usd_per_million_successful_requests"] == pytest.approx(
        hourly * 1_000_000 / (success * 3_600)
    )
    assert (total - reserve) * per_gpu * fraction >= target
    assert (active - 1) * per_gpu * fraction < target


@pytest.mark.parametrize(
    "parameter, value",
    [
        ("target_qps", 0),
        ("qps_per_gpu", 0),
        ("qps_per_gpu", float("inf")),
        ("headroom", 1.1),
        ("headroom", float("nan")),
        ("failures", -1),
        ("gpu_hourly_cost", -1),
        ("gpu_hourly_cost", float("nan")),
        ("other_hourly_cost", float("inf")),
        ("successful_qps", 0),
    ],
)
def test_capacity_rejects_invalid_design_inputs(parameter, value):
    parameters = {
        "target_qps": 10_000,
        "qps_per_gpu": 2_000,
        "headroom": 0.7,
        "failures": 1,
        "gpu_hourly_cost": 3,
        "other_hourly_cost": 5,
        "successful_qps": 10_000,
    }
    parameters[parameter] = value
    with pytest.raises(ValueError):
        estimate_capacity(**parameters)
