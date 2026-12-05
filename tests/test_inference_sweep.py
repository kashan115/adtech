import importlib

import numpy as np
import pytest

pytest.importorskip("torch")

from adtech_lab.common import read_json
from adtech_lab.data import synthetic_dataset, synthetic_records
from adtech_lab.training import train_comparison


def test_sweep_reuses_identical_weights_and_real_records_for_large_batches(tmp_path):
    module = importlib.import_module("adtech_lab.inference_sweep")
    training = tmp_path / "training"
    train_comparison(
        synthetic_dataset(100, 32, 42),
        training,
        models=("mlp",),
        buckets=32,
        embedding_dim=4,
        epochs=1,
        iterations=1,
        warmup=0,
        threads=1,
    )
    records = synthetic_records(70, 19)
    row_file = tmp_path / "rows.txt"
    row_file.write_text(
        "".join(
            "\t".join([str(index % 2), *map(str, row.dense), *row.categorical]) + "\n"
            for index, row in enumerate(records)
        ),
        encoding="utf-8",
    )
    output = tmp_path / "sweep"
    report = module.run_sweep(
        training,
        row_file,
        output,
        start_row=6,
        rows=65,
        models=("mlp",),
        devices=("cpu",),
        batches=(1, 65),
        repeats=2,
        iterations=2,
        warmup=1,
        http_rates=(),
        threads=1,
    )
    assert report["input"]["source_rows_1_based"] == [6, 70]
    assert report["input"]["records_are_repeated"] is False
    assert len(report["resident"]) == 2
    assert {row["batch_size"] for row in report["resident"]} == {1, 65}
    for row in report["resident"]:
        assert len(row["trials"]) == 2
        assert row["checkpoint_sha256"] == report["input"]["checkpoint_sha256"]["mlp"]
        assert row["max_absolute_error_vs_cpu"] < 1e-5
        assert row["median_examples_per_second"] > 0
    assert read_json(output / "analysis.json") == report
    with pytest.raises(FileExistsError):
        module.run_sweep(training, row_file, output)


def test_sweep_rejects_insufficient_rows_instead_of_repeating_features(tmp_path):
    module = importlib.import_module("adtech_lab.inference_sweep")
    record = synthetic_records(1)[0]
    row_file = tmp_path / "rows.txt"
    row_file.write_text(
        "\t".join(["0", *map(str, record.dense), *record.categorical]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="distinct source rows"):
        module.run_sweep(
            tmp_path,
            row_file,
            tmp_path / "output",
            start_row=1,
            rows=2,
            batches=(2,),
            devices=("cpu",),
            http_rates=(),
        )
    assert not (tmp_path / "output").exists()


def test_sweep_http_saves_payload_identity_outcomes_and_cleanup(tmp_path, monkeypatch):
    module = importlib.import_module("adtech_lab.inference_sweep")
    training = tmp_path / "training"
    train_comparison(
        synthetic_dataset(100, 32, 42),
        training,
        models=("mlp",),
        buckets=32,
        embedding_dim=4,
        epochs=1,
        iterations=1,
        warmup=0,
        threads=1,
    )
    records = synthetic_records(64, 13)
    row_file = tmp_path / "rows.txt"
    row_file.write_text(
        "".join("\t".join(["0", *map(str, row.dense), *row.categorical]) + "\n" for row in records),
        encoding="utf-8",
    )

    # Real worker tests cover subprocess ownership; avoid network timing in this unit test.
    def workers(checkpoint, supplied, folder, **settings):
        np.testing.assert_array_equal(supplied[0].dense, records[0].dense)
        assert settings["rate"] in (40, 160)
        assert settings["device"] == "cpu"
        folder.mkdir(parents=True, exist_ok=False)
        return {
            "batch_size": len(supplied),
            "arrival_rate_requests_per_second": settings["rate"],
            "fraction_offered_successful_within_slo": 1.0,
            "slo_goodput_requests_per_second": settings["rate"] - 0.1,
            "cleanup": {"all_owned_processes_stopped": True},
            "queue_samples": [{"transient": True}],
            "request_payload_sha256": "fixture",
        }

    monkeypatch.setattr(module, "run_workers", workers)
    report = module.run_sweep(
        training,
        row_file,
        tmp_path / "output",
        start_row=1,
        rows=64,
        models=("mlp",),
        devices=("cpu",),
        batches=(1,),
        repeats=1,
        iterations=1,
        warmup=0,
        threads=1,
        http_rates=(40, 160),
        http_batches=(1, 64),
        http_duration=0.1,
    )
    assert len(report["http"]) == 4
    assert all(row["cleanup"]["all_owned_processes_stopped"] for row in report["http"])
    assert all("queue_samples" not in row for row in report["http"])
    assert read_json(tmp_path / "output" / "inputs.json")["source_rows_1_based"] == [1, 64]
