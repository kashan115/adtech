from __future__ import annotations

import json
import math
import os
import platform
from importlib.util import find_spec
from pathlib import Path

import numpy as np


def write_json(path: str | Path, value: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def positive(value: float, name: str, *, allow_zero: bool = False) -> None:
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")


def latency_summary(seconds: list[float]) -> dict:
    if not seconds:
        return {"samples": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    values = np.asarray(seconds, dtype=np.float64) * 1000
    return {
        "samples": len(seconds),
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def environment() -> dict:
    rss = None
    memory_status = 'unavailable: install the optional "metrics" extra for process RSS'
    if find_spec("psutil") is not None:
        import psutil

        rss = psutil.Process().memory_info().rss
        memory_status = "measured current process RSS, not peak RSS"
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "numpy": np.__version__,
        "process_rss_bytes": rss,
        "process_rss_status": memory_status,
    }


def sigmoid(values: np.ndarray) -> np.ndarray:
    bounded = np.clip(values, -80, 80)
    return 1 / (1 + np.exp(-bounded))


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if (
        labels.shape != probabilities.shape
        or not labels.size
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Expected equally sized binary labels and finite probabilities in [0, 1]")
    p = np.clip(probabilities, 1e-7, 1 - 1e-7)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    auc = None
    if positives and negatives:
        order = np.argsort(probabilities, kind="stable")
        scores = probabilities[order]
        starts = np.r_[0, np.flatnonzero(np.diff(scores)) + 1]
        ends = np.r_[starts[1:], len(scores)]
        ranks = np.repeat((starts + ends + 1) / 2, ends - starts)
        rank_sum = ranks[labels[order] == 1].sum()
        auc = float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))
    ece = 0.0
    bins = np.minimum((probabilities * 10).astype(int), 9)
    for index in range(10):
        mask = bins == index
        if mask.any():
            ece += float(mask.mean() * abs(labels[mask].mean() - probabilities[mask].mean()))
    return {
        "examples": len(labels),
        "positive_rate": float(labels.mean()),
        "log_loss": float(-(labels * np.log(p) + (1 - labels) * np.log1p(-p)).mean()),
        "roc_auc": auc,
        "auc_note": None if auc is not None else "Undefined: holdout contains only one class",
        "brier_score": float(np.square(labels - probabilities).mean()),
        "ece_10_bins": ece,
    }
