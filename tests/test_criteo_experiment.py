import gzip
import io
import json
import tarfile

import numpy as np
import pytest

from adtech_lab.common import binary_metrics
from adtech_lab.criteo_experiment import (
    LimitedReader,
    extract_training_prefix,
    file_sha256,
    profile_rows,
    run_experiment,
)


def labeled_rows(count=100):
    return [
        "\t".join(
            [
                str(index % 2),
                str(index),
                "",
                "-1",
                *(["2"] * 10),
                "train-only" if index < 80 else "new-in-holdout",
                "",
                *([f"{index % 7:x}"] * 24),
            ]
        )
        + "\n"
        for index in range(count)
    ]


def archive_bytes(rows, *, filename="train.txt", readme=b"Dataset: dac-v1\n"):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        for name, content in (
            ("readme.txt", readme),
            ("test.txt", b"unlabeled test rows must be skipped\n"),
            (filename, "".join(rows).encode()),
        ):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return gzip.compress(raw.getvalue())


def test_extracts_exact_training_prefix_and_records_integrity_limits(tmp_path):
    rows = labeled_rows()
    compressed = archive_bytes(rows)
    target = tmp_path / "train.txt"
    result = extract_training_prefix(io.BytesIO(compressed), target, 20)
    assert target.read_bytes() == "".join(rows[:20]).encode()
    assert result["rows"] == 20
    assert result["sample_sha256"] == file_sha256(target)
    assert result["compressed_bytes_read"] <= len(compressed)
    assert result["full_archive_checksum_verified"] is False
    assert result["skipped_members"][0]["name"] == "test.txt"


@pytest.mark.parametrize(
    ("rows", "filename", "readme", "error"),
    [
        (labeled_rows(5), "train.txt", b"Dataset: dac-v1", "training row 6"),
        (["bad\n"] * 20, "train.txt", b"Dataset: dac-v1", "training row 1"),
        (labeled_rows(), "../train.txt", b"Dataset: dac-v1", "did not contain train.txt"),
        (labeled_rows(), "train.txt", b"not Criteo", "does not identify"),
    ],
)
def test_rejects_wrong_incomplete_or_unsafe_archive(tmp_path, rows, filename, readme, error):
    compressed = archive_bytes(rows, filename=filename, readme=readme)
    with pytest.raises(ValueError, match=error):
        extract_training_prefix(io.BytesIO(compressed), tmp_path / "train.txt", 20)
    assert not (tmp_path.parent / "train.txt").exists()


def test_download_limit_is_enforced_and_existing_file_is_not_overwritten(tmp_path):
    reader = LimitedReader(io.BytesIO(b"abcdef"), 3)
    assert reader.read(10) == b"abc"
    with pytest.raises(ValueError, match="byte limit"):
        reader.read(1)
    target = tmp_path / "train.txt"
    target.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        extract_training_prefix(io.BytesIO(archive_bytes(labeled_rows())), target, 20)
    assert target.read_text() == "keep"


def test_profiles_missing_negative_and_unseen_values_using_train_only(tmp_path):
    target = tmp_path / "train.txt"
    target.write_text("".join(labeled_rows()), encoding="utf-8")
    profile = profile_rows(target, 100, 80)
    assert profile["numeric_missing_by_field"][1] == 100
    assert profile["numeric_negative_by_field"][2] == 100
    assert profile["categorical_missing_by_field"][1] == 100
    assert profile["train_distinct_nonmissing_categories_by_field"][0] == 1
    assert profile["holdout_nonmissing_categories_unseen_in_train_by_field"][0] == 20
    assert profile["label_counts_zero_one"] == {"train": [40, 40], "holdout": [10, 10]}
    assert profile["examples"][0]["source_row_1_based"] == 81
    assert profile["examples"][0]["raw_numeric"][1] is None
    assert profile["examples"][0]["record"]["dense"][1] == 0
    assert profile["duplicate_feature_vectors"]["holdout_features_seen_in_train"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_file_pipeline_reloads_models_and_metrics(tmp_path, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware is unavailable")
    data = tmp_path / "data"
    data.mkdir()
    raw = data / "train.txt"
    raw.write_text("".join(labeled_rows()), encoding="utf-8")
    (data / "source.json").write_text(
        json.dumps({"rows": 100, "sample_sha256": file_sha256(raw)}), encoding="utf-8"
    )
    output = tmp_path / "output"
    report = run_experiment(
        data,
        output,
        buckets=32,
        embedding_dim=4,
        epochs=1,
        batch_size=16,
        threads=1,
        iterations=2,
        warmup=1,
        device=device,
    )
    assert report["split"]["train_rows"] == 80
    assert report["split"]["holdout_rows"] == 20
    assert report["baseline"]["probability_fitted_on_train_only"] == 0.5
    assert report["baseline"]["holdout"]["roc_auc"] == 0.5
    assert len(report["runs"]) == 3
    for run in report["runs"]:
        assert run["device"] == device
        assert run["checkpoint_reload_matches_report"]
        assert run["raw_input_matches_encoded_prediction"]
        saved = np.loadtxt(output / f"holdout-{run['model']}.csv", delimiter=",", skiprows=1)
        metrics = binary_metrics(saved[:, 1], saved[:, 2])
        for key in ("log_loss", "roc_auc", "brier_score", "ece_10_bins"):
            assert metrics[key] == pytest.approx(run["holdout"][key], abs=1e-7)
        assert saved[0, 0] == 81
    examples = json.loads((output / "examples.json").read_text())["examples"]
    assert len(examples) == 3
    assert set(examples[0]["predicted_click_probability"]) == {"logistic", "mlp", "dlrm"}
    with pytest.raises(FileExistsError):
        run_experiment(data, output)
    raw.write_text(raw.read_text() + labeled_rows(1)[0], encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        run_experiment(data, tmp_path / "different-output")
