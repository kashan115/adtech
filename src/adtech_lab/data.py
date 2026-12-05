from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from adtech_lab.common import sigmoid

DENSE_FIELDS = 13
CATEGORICAL_FIELDS = 26
SCHEMA_VERSION = 1
HASH_ALGORITHM = "blake2b-64-field-prefixed-v1"


@dataclass(frozen=True)
class Record:
    dense: list[float]
    categorical: list[str | None]

    def validate(self) -> None:
        if len(self.dense) != DENSE_FIELDS or len(self.categorical) != CATEGORICAL_FIELDS:
            raise ValueError("Each record requires exactly 13 dense and 26 categorical fields")
        if not all(math.isfinite(value) for value in self.dense):
            raise ValueError("Dense fields must be finite")
        if not all(value is None or isinstance(value, str) for value in self.categorical):
            raise ValueError("Categorical fields must be strings or null")


def category_bucket(value: str | None, field: int, buckets: int) -> int:
    if buckets < 2:
        raise ValueError("buckets must be at least 2 (bucket 0 is reserved for missing values)")
    if value is None or value == "":
        return 0
    digest = hashlib.blake2b(f"{field}:{value}".encode(), digest_size=8).digest()
    return 1 + int.from_bytes(digest, "little") % (buckets - 1)


def encode_records(records: list[Record], buckets: int) -> tuple[np.ndarray, np.ndarray]:
    if not records:
        raise ValueError("At least one record is required")
    if buckets < 2:
        raise ValueError("buckets must be at least 2")
    for record in records:
        record.validate()
    raw = np.asarray([record.dense for record in records], dtype=np.float64)
    dense = np.log1p(np.maximum(raw, 0)).astype(np.float32)
    categories = np.asarray(
        [
            [
                category_bucket(value, field, buckets)
                for field, value in enumerate(record.categorical)
            ]
            for record in records
        ],
        dtype=np.int64,
    )
    return dense, categories


@dataclass(frozen=True)
class Preprocessor:
    buckets: int
    mean: list[float]
    scale: list[float]
    schema_version: int = SCHEMA_VERSION
    hash_algorithm: str = HASH_ALGORITHM

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION or self.hash_algorithm != HASH_ALGORITHM:
            raise ValueError("Unsupported feature schema or hashing algorithm")
        if self.buckets < 2 or len(self.mean) != DENSE_FIELDS or len(self.scale) != DENSE_FIELDS:
            raise ValueError("Invalid preprocessing dimensions")
        if not all(math.isfinite(v) for v in self.mean + self.scale):
            raise ValueError("Preprocessing statistics must be finite")
        if not all(v > 0 for v in self.scale):
            raise ValueError("Preprocessing scales must be positive")

    @classmethod
    def fit(cls, train_dense: np.ndarray, buckets: int) -> Preprocessor:
        if train_dense.ndim != 2 or train_dense.shape[1] != DENSE_FIELDS or not len(train_dense):
            raise ValueError("Expected a nonempty training matrix with 13 dense fields")
        return cls(
            buckets,
            train_dense.mean(axis=0).astype(float).tolist(),
            np.maximum(train_dense.std(axis=0), 1e-6).astype(float).tolist(),
        )

    def normalize(self, dense: np.ndarray) -> np.ndarray:
        return np.asarray(
            (dense - np.asarray(self.mean)) / np.asarray(self.scale), dtype=np.float32
        )

    def transform(self, records: list[Record]) -> tuple[np.ndarray, np.ndarray]:
        dense, categories = encode_records(records, self.buckets)
        return self.normalize(dense), categories

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Dataset:
    dense: np.ndarray
    categorical: np.ndarray
    labels: np.ndarray
    source: str
    target: str


def synthetic_records(rows: int, seed: int = 42) -> list[Record]:
    if rows < 1:
        raise ValueError("rows must be positive")
    rng = np.random.default_rng(seed)
    dense = rng.lognormal(1, 1, (rows, DENSE_FIELDS))
    categories = rng.integers(0, 100, (rows, CATEGORICAL_FIELDS))
    return [
        Record(values.tolist(), [f"{value:x}" for value in cats])
        for values, cats in zip(dense, categories, strict=True)
    ]


def synthetic_dataset(rows: int, buckets: int, seed: int, target: str = "ctr") -> Dataset:
    if target not in {"ctr", "cvr"}:
        raise ValueError("target must be ctr or cvr")
    dense, categories = encode_records(synthetic_records(rows, seed), buckets)
    rng = np.random.default_rng(seed + 1)
    category_effect = (categories[:, 0] % 7 - 3) / 5
    if target == "ctr":
        logits = -1.8 + 0.9 * (dense[:, 0] - 1.3) + category_effect
    else:
        # These are synthetic clicked examples, not conversion labels from Criteo.
        logits = -2.4 + 0.8 * (dense[:, 1] - 1.3) - 0.6 * category_effect
    labels = rng.binomial(1, sigmoid(logits)).astype(np.float32)
    return Dataset(dense, categories, labels, f"synthetic_{target}", target)


def load_criteo(path: str | Path, max_rows: int, buckets: int) -> Dataset:
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    dense_rows: list[np.ndarray] = []
    category_rows: list[np.ndarray] = []
    labels: list[float] = []
    with Path(path).open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        for line_number, fields in enumerate(reader, start=1):
            if len(fields) != 1 + DENSE_FIELDS + CATEGORICAL_FIELDS:
                raise ValueError(f"Criteo line {line_number}: expected 40 tab-separated columns")
            if fields[0] not in {"0", "1"}:
                raise ValueError(f"Criteo line {line_number}: label must be 0 or 1")
            try:
                record = Record(
                    [float(value) if value else 0.0 for value in fields[1:14]], fields[14:]
                )
                dense, categories = encode_records([record], buckets)
            except ValueError as error:
                raise ValueError(f"Criteo line {line_number}: {error}") from error
            dense_rows.append(dense[0])
            category_rows.append(categories[0])
            labels.append(float(fields[0]))
            if len(labels) == max_rows:
                break
    if not labels:
        raise ValueError("Criteo file is empty")
    return Dataset(
        np.asarray(dense_rows, dtype=np.float32),
        np.asarray(category_rows, dtype=np.int64),
        np.asarray(labels, dtype=np.float32),
        "criteo_labeled_tsv",
        "ctr",
    )
