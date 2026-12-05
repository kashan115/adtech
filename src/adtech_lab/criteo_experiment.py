from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tarfile
import time
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit

import numpy as np

from adtech_lab.common import binary_metrics, read_json, write_json
from adtech_lab.data import Record, load_criteo

SOURCE_PAGE = "https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/"
CHALLENGE_PAGE = "https://www.kaggle.com/c/criteo-display-ad-challenge/data"
MIRROR_PAGE = "https://figshare.com/articles/dataset/5732310/1"
MIRROR_URL = "https://ndownloader.figshare.com/files/10082655"
ARCHIVE_BYTES = 4_576_820_670
ARCHIVE_PUBLISHED_MD5 = "df9b1b3766d9ff91d5ca3eb3d23bed27"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
MAX_DOWNLOAD_BYTES = 1024**3
MODELS = ("logistic", "mlp", "dlrm")


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class LimitedReader:
    """Limit transferred compressed bytes, including skipped archive members."""

    def __init__(self, source: BinaryIO, limit: int) -> None:
        self.source = source
        self.limit = limit
        self.bytes_read = 0
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        remaining = self.limit - self.bytes_read
        if remaining <= 0:
            raise ValueError("Download byte limit reached before the requested training prefix")
        size = min(size if size >= 0 else 65536, remaining)
        content = self.source.read(size)
        self.bytes_read += len(content)
        self.digest.update(content)
        return content


def extract_training_prefix(
    source: BinaryIO, destination: Path, rows: int, byte_limit: int = MAX_DOWNLOAD_BYTES
) -> dict:
    if rows < 20 or byte_limit < 1:
        raise ValueError("Require at least 20 rows and a positive download byte limit")
    limited = LimitedReader(source, byte_limit)
    skipped = []
    readme = None
    with tarfile.open(fileobj=limited, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name == "readme.txt":
                if member.size > 20000:
                    raise ValueError("Unexpectedly large dataset README")
                extracted = archive.extractfile(member)
                assert extracted is not None
                readme = extracted.read()
                if b"Dataset: dac-v1" not in readme:
                    raise ValueError("Archive README does not identify the dac-v1 dataset")
            elif member.name == "train.txt":
                if readme is None:
                    raise ValueError("Expected the dac-v1 README before train.txt")
                extracted = archive.extractfile(member)
                assert extracted is not None
                with destination.open("xb") as target:
                    for index in range(rows):
                        line = extracted.readline(16384)
                        fields = line.rstrip(b"\r\n").split(b"\t")
                        if (
                            not line.endswith(b"\n")
                            or len(fields) != 40
                            or fields[0] not in {b"0", b"1"}
                        ):
                            raise ValueError(f"Invalid or missing labeled training row {index + 1}")
                        target.write(line)
                return {
                    "dataset_version": "dac-v1",
                    "archive_member": "train.txt",
                    "member_total_bytes": member.size,
                    "selection": "First N consecutive labeled rows of train.txt; not random",
                    "rows": rows,
                    "sample_bytes": destination.stat().st_size,
                    "sample_sha256": file_sha256(destination),
                    "compressed_bytes_read": limited.bytes_read,
                    "compressed_prefix_sha256": limited.digest.hexdigest(),
                    "archive_readme_sha256": hashlib.sha256(readme).hexdigest(),
                    "skipped_members": skipped,
                    "full_archive_checksum_verified": False,
                    "integrity_boundary": (
                        "Partial gzip stream: full archive MD5 and final gzip CRC not checked. "
                        "SHA-256 values identify the received compressed prefix and saved rows."
                    ),
                }
            else:
                skipped.append({"name": member.name, "uncompressed_bytes": member.size})
    raise ValueError("Archive did not contain train.txt")


def download_prefix(output: str | Path, rows: int = 100000) -> dict:
    if not 20 <= rows <= 1_000_000:
        raise ValueError("This bounded CPU lab accepts 20 to 1,000,000 rows")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    temporary = destination / "train.txt.part"
    request = urllib.request.Request(
        MIRROR_URL, headers={"Range": f"bytes=0-{MAX_DOWNLOAD_BYTES - 1}"}
    )
    print("Streaming the public archive; skipping test.txt without saving it.", flush=True)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", content_range)
            if response.status != 206 or match is None or int(match[2]) != ARCHIVE_BYTES:
                raise ValueError("Mirror did not return the expected bounded archive byte range")
            details = extract_training_prefix(response, temporary, rows)
            final = urlsplit(response.url)
            endpoint = {"host": final.netloc, "path": final.path}
        temporary.rename(destination / "train.txt")
    finally:
        temporary.unlink(missing_ok=True)
    manifest = {
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "dataset": "Criteo 2014 Display Advertising Challenge",
        "creator": "Criteo",
        "challenge_url": CHALLENGE_PAGE,
        "original_source_and_terms_url": SOURCE_PAGE,
        "mirror_page": MIRROR_PAGE,
        "mirror_download_url": MIRROR_URL,
        "mirror_metadata_url": "https://api.figshare.com/v2/articles/5732310",
        "resolved_public_endpoint": endpoint,
        "original_license": "CC-BY-NC-SA-4.0",
        "license_url": LICENSE_URL,
        "license_note": (
            "Use Criteo's original Attribution-NonCommercial-ShareAlike terms, not the "
            "mirror's conflicting CC0 metadata. Educational use; no production-use permission."
        ),
        "archive_total_bytes": ARCHIVE_BYTES,
        "archive_published_md5_not_verified": ARCHIVE_PUBLISHED_MD5,
        "download_byte_limit": MAX_DOWNLOAD_BYTES,
        "download_seconds": time.perf_counter() - started,
        **details,
    }
    write_json(destination / "source.json", manifest)
    print(
        f"Saved {rows:,} real labeled rows; received "
        f"{details['compressed_bytes_read'] / 1024**2:.1f} MiB of the archive.",
        flush=True,
    )
    return manifest


def profile_rows(path: Path, rows: int, train_rows: int) -> dict:
    missing_dense = np.zeros(13, dtype=np.int64)
    negative_dense = np.zeros(13, dtype=np.int64)
    missing_categorical = np.zeros(26, dtype=np.int64)
    train_values = [set() for _ in range(26)]
    unseen_holdout = np.zeros(26, dtype=np.int64)
    observed_holdout = np.zeros(26, dtype=np.int64)
    label_counts = {"train": [0, 0], "holdout": [0, 0]}
    examples = []
    duplicates = {"train": 0, "holdout_features_seen_in_train": 0}
    train_signatures = set()
    with path.open(encoding="utf-8", newline="") as source:
        for index, fields in enumerate(csv.reader(source, delimiter="\t")):
            if index == rows:
                break
            split = "train" if index < train_rows else "holdout"
            label_counts[split][int(fields[0])] += 1
            numeric = fields[1:14]
            categorical = fields[14:]
            missing_dense += [value == "" for value in numeric]
            negative_dense += [bool(value) and float(value) < 0 for value in numeric]
            missing_categorical += [value == "" for value in categorical]
            signature = hashlib.sha256("\t".join(fields[1:]).encode()).digest()
            if split == "train":
                duplicates["train"] += int(signature in train_signatures)
                train_signatures.add(signature)
                for values, value in zip(train_values, categorical, strict=True):
                    if value:
                        values.add(value)
            else:
                duplicates["holdout_features_seen_in_train"] += int(signature in train_signatures)
                for field, value in enumerate(categorical):
                    if value:
                        observed_holdout[field] += 1
                        unseen_holdout[field] += int(value not in train_values[field])
                if len(examples) < 3:
                    examples.append(
                        {
                            "source_row_1_based": index + 1,
                            "observed_click": int(fields[0]),
                            "raw_numeric": [float(value) if value else None for value in numeric],
                            "record": asdict(
                                Record(
                                    [float(value) if value else 0.0 for value in numeric],
                                    [value or None for value in categorical],
                                )
                            ),
                        }
                    )
    if sum(sum(counts) for counts in label_counts.values()) != rows:
        raise ValueError("Data profile did not read the expected number of rows")
    return {
        "label_counts_zero_one": label_counts,
        "numeric_missing_by_field": missing_dense.tolist(),
        "numeric_negative_by_field": negative_dense.tolist(),
        "categorical_missing_by_field": missing_categorical.tolist(),
        "train_distinct_nonmissing_categories_by_field": [len(v) for v in train_values],
        "holdout_nonmissing_categories_unseen_in_train_by_field": unseen_holdout.tolist(),
        "holdout_nonmissing_category_values_by_field": observed_holdout.tolist(),
        "duplicate_feature_vectors": duplicates,
        "examples": examples,
    }


def run_experiment(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    buckets: int = 4096,
    embedding_dim: int = 16,
    epochs: int = 5,
    batch_size: int = 512,
    threads: int = 4,
    iterations: int = 1000,
    warmup: int = 100,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    import torch

    from adtech_lab.models import Predictor
    from adtech_lab.training import train_comparison

    data_path = Path(data_dir)
    manifest = read_json(data_path / "source.json")
    raw = data_path / "train.txt"
    if file_sha256(raw) != manifest["sample_sha256"]:
        raise ValueError("Training file SHA-256 does not match its source manifest")
    dataset = load_criteo(raw, manifest["rows"], buckets)
    if len(dataset.labels) != manifest["rows"]:
        raise ValueError("Training file does not contain the declared row count")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    split = int(len(dataset.labels) * 0.8)
    if len(np.unique(dataset.labels[:split])) != 2:
        raise ValueError("Training rows must contain both clicked and non-clicked examples")
    if len(np.unique(dataset.labels[split:])) != 2:
        raise ValueError("Holdout rows must contain both classes for this comparison")
    print(f"Training on {split:,} rows; holding out {len(dataset.labels) - split:,}.", flush=True)
    started = time.perf_counter()
    report = train_comparison(
        dataset,
        output,
        buckets=buckets,
        models=MODELS,
        devices=(device,),
        embedding_dim=embedding_dim,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        threads=threads,
        iterations=iterations,
        warmup=warmup,
    )
    profile = profile_rows(raw, len(dataset.labels), split)
    examples = profile.pop("examples")
    records = [Record(**example["record"]) for example in examples]
    constant = float(dataset.labels[:split].astype(np.float64).mean())
    analysis = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": (
            f"Real Criteo dac-v1 prefix, three {device.upper()} models; not synthetic, "
            "not the full dataset, and not an official Kaggle score."
        ),
        "source": manifest,
        "configuration": {
            "rows": len(dataset.labels),
            "buckets": buckets,
            "embedding_dim": embedding_dim,
            "epochs": epochs,
            "batch_size": batch_size,
            "threads": threads,
            "iterations": iterations,
            "warmup": warmup,
            "seed": seed,
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "precision": "float32",
            "models": list(MODELS),
            "devices": [device],
            "model_selection": "Fixed configuration; no tuning or selection using holdout labels",
        },
        "environment": report["environment"],
        "split": report["split"],
        "profile": profile,
        "baseline": {
            "probability_fitted_on_train_only": constant,
            "holdout": binary_metrics(
                dataset.labels[split:], np.full(len(dataset.labels) - split, constant)
            ),
        },
        "runs": [],
    }
    for run in report["runs"]:
        predictor = Predictor(run["checkpoint"], device)
        normalized = predictor.preprocessor.normalize(dataset.dense)
        probabilities = []
        with torch.inference_mode():
            for offset in range(0, len(dataset.labels), batch_size):
                logits = predictor.model(
                    torch.from_numpy(normalized[offset : offset + batch_size]).to(predictor.device),
                    torch.from_numpy(dataset.categorical[offset : offset + batch_size]).to(
                        predictor.device
                    ),
                )
                probabilities.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        predicted = np.concatenate(probabilities)
        holdout = binary_metrics(dataset.labels[split:], predicted[split:])
        for metric in ("roc_auc", "log_loss", "brier_score", "ece_10_bins"):
            if not np.isclose(holdout[metric], run["holdout"][metric], atol=1e-7, rtol=0):
                raise ValueError(f"Reloaded {run['model']} did not reproduce holdout {metric}")
        example_predictions = predictor.predict(records)
        if not np.allclose(example_predictions, predicted[split : split + 3], atol=1e-6, rtol=0):
            raise ValueError("Raw-input prediction differs from encoded holdout inference")
        for example, probability in zip(examples, example_predictions, strict=True):
            example.setdefault("predicted_click_probability", {})[run["model"]] = float(probability)
        with (output / f"holdout-{run['model']}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as target:
            writer = csv.writer(target)
            writer.writerow(["source_row_1_based", "observed_click", "predicted_click_probability"])
            writer.writerows(
                (split + index + 1, int(label), float(probability))
                for index, (label, probability) in enumerate(
                    zip(dataset.labels[split:], predicted[split:], strict=True)
                )
            )
        analysis["runs"].append(
            {
                **run,
                "checkpoint": Path(run["checkpoint"]).name,
                "checkpoint_sha256": file_sha256(run["checkpoint"]),
                "final_training": binary_metrics(dataset.labels[:split], predicted[:split]),
                "checkpoint_reload_matches_report": True,
                "raw_input_matches_encoded_prediction": True,
                "embedding_bytes": sum(
                    parameter.numel() * parameter.element_size()
                    for table in predictor.model.categories
                    for parameter in table.parameters()
                ),
            }
        )
        print(
            f"{run['model']}: holdout AUC={holdout['roc_auc']:.4f}, "
            f"log loss={holdout['log_loss']:.4f}",
            flush=True,
        )
    analysis["experiment_seconds"] = time.perf_counter() - started
    analysis["source_code_sha256"] = {
        name: file_sha256(Path(__file__).parent / name)
        for name in ("criteo_experiment.py", "data.py", "models.py", "training.py", "common.py")
    }
    analysis["local_only_artifacts"] = (
        "Raw train.txt, model checkpoints, and full row-level predictions stay local; "
        "publish the source manifest, aggregate metrics, and three attributed examples only."
    )
    write_json(output / "analysis.json", analysis)
    write_json(
        output / "examples.json",
        {
            "attribution": "Criteo Display Advertising Challenge (dac-v1)",
            "original_source": SOURCE_PAGE,
            "license": "CC-BY-NC-SA-4.0",
            "license_url": LICENSE_URL,
            "changes": "Three held-out rows; missing values normalized; model predictions added",
            "examples": examples,
        },
    )
    write_json(output / "source.json", manifest)
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="A bounded, real Criteo CPU/CUDA experiment")
    commands = parser.add_subparsers(dest="operation", required=True)
    download = commands.add_parser(
        "download", help="Download a labeled prefix from a public mirror"
    )
    download.add_argument("--rows", type=int, default=100000)
    download.add_argument("--output", required=True)
    run = commands.add_parser(
        "run", help="Train, reload, evaluate and profile three models on CPU or CUDA"
    )
    run.add_argument("--data", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for flag, default in (
        ("buckets", 4096),
        ("embedding-dim", 16),
        ("epochs", 5),
        ("batch-size", 512),
        ("threads", 4),
        ("iterations", 1000),
        ("warmup", 100),
        ("seed", 42),
    ):
        run.add_argument(f"--{flag}", type=int, default=default)
    args = parser.parse_args()
    if args.operation == "download":
        result = download_prefix(args.output, args.rows)
        print(json.dumps({"rows": result["rows"], "sha256": result["sample_sha256"]}, indent=2))
    else:
        settings = vars(args).copy()
        for key in ("operation", "data", "output"):
            settings.pop(key)
        result = run_experiment(args.data, args.output, **settings)
        print(json.dumps({"scope": result["scope"], "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
