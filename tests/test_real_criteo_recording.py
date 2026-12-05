import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "artifacts" / "lab1-real-criteo-cpu-20261012"


class Guide(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = []
        self.links = []
        self.rows = {}
        self.table = None
        self.row = None
        self.cells = []
        self.cell = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])
        if tag == "table":
            self.table = attrs.get("id")
        if tag == "tr":
            self.row = attrs
            self.cells = []
        if tag in {"td", "th"}:
            self.cell = []

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.cells.append("".join(self.cell).strip())
            self.cell = None
        if tag == "tr" and self.table and self.row:
            self.rows.setdefault(self.table, []).append((self.row, self.cells))
        if tag == "table":
            self.table = None


@pytest.fixture
def recorded():
    analysis = json.loads((RECORDING / "analysis.json").read_text(encoding="utf-8"))
    guide = Guide((ROOT / "lab1-real-criteo-walkthrough.html").read_text(encoding="utf-8"))
    return analysis, guide


def test_real_recording_scope_and_baseline(recorded):
    analysis, _ = recorded
    assert analysis["source"]["dataset_version"] == "dac-v1"
    assert analysis["source"]["full_archive_checksum_verified"] is False
    assert analysis["source"]["original_license"] == "CC-BY-NC-SA-4.0"
    assert analysis["source"]["sample_sha256"] == (
        "60f36a031bfe6f8ed9d9afeb5fdb4421091e98f3e1df236f38f18808d0493802"
    )
    assert analysis["configuration"]["rows"] == 100000
    assert analysis["split"]["train_rows"] == 80000
    assert analysis["split"]["holdout_rows"] == 20000
    counts = analysis["profile"]["label_counts_zero_one"]
    assert analysis["baseline"]["probability_fitted_on_train_only"] == counts["train"][1] / 80000
    assert analysis["baseline"]["holdout"]["positive_rate"] == counts["holdout"][1] / 20000
    assert all(run["device"] == "cpu" for run in analysis["runs"])


def test_every_quality_generalization_and_memory_cell_matches_evidence(recorded):
    analysis, guide = recorded
    runs = {run["model"]: run for run in analysis["runs"]}
    for attrs, cells in guide.rows["quality-results"]:
        metrics = (
            analysis["baseline"]["holdout"]
            if attrs["data-model"] == "constant"
            else runs[attrs["data-model"]]["holdout"]
        )
        assert cells[1:] == [
            f"{metrics['roc_auc']:.4f}",
            f"{metrics['log_loss']:.4f}",
            f"{metrics['brier_score']:.4f}",
            f"{100 * metrics['ece_10_bins']:.4f}",
        ]
    assert len(guide.rows["quality-results"]) == 4
    for attrs, cells in guide.rows["generalization-results"]:
        run = runs[attrs["data-model"]]
        assert cells[1:] == [
            f"{run['final_training']['roc_auc']:.4f}",
            f"{run['holdout']['roc_auc']:.4f}",
            f"{run['final_training']['log_loss']:.4f}",
            f"{run['holdout']['log_loss']:.4f}",
        ]
    for attrs, cells in guide.rows["memory-results"]:
        run = runs[attrs["data-model"]]
        assert cells[1:] == [
            f"{run['parameters']:,}",
            f"{run['parameter_bytes'] / 1024**2:.3f}",
            f"{100 * run['embedding_bytes'] / run['parameter_bytes']:.2f}%",
            f"{run['training_seconds']:.2f}",
        ]


def test_all_twelve_forward_benchmarks_match_recorded_values(recorded):
    analysis, guide = recorded
    expected = {
        (run["model"], measurement["batch_size"]): measurement
        for run in analysis["runs"]
        for measurement in run["inference"]
    }
    assert len(guide.rows["speed-results"]) == len(expected) == 12
    for attrs, cells in guide.rows["speed-results"]:
        measurement = expected[(attrs["data-model"], int(attrs["data-batch"]))]
        assert cells[1:] == [
            str(measurement["batch_size"]),
            f"{measurement['p50_ms']:.3f}",
            f"{measurement['p99_ms']:.3f}",
            f"{measurement['examples_per_second']:,.0f}",
        ]
        assert measurement["samples"] == 1000
        assert measurement["cuda_peak_allocated_bytes"] is None


def test_actual_example_probabilities_and_original_attribution(recorded):
    _, guide = recorded
    document = json.loads((RECORDING / "examples.json").read_text(encoding="utf-8"))
    assert document["license"] == "CC-BY-NC-SA-4.0"
    examples = {row["source_row_1_based"]: row for row in document["examples"]}
    assert len(guide.rows["example-results"]) == len(examples) == 3
    for attrs, cells in guide.rows["example-results"]:
        example = examples[int(attrs["data-source-row"])]
        assert cells == [
            f"{example['source_row_1_based']:,}",
            str(example["observed_click"]),
            *[
                f"{example['predicted_click_probability'][kind]:.6f}"
                for kind in ("logistic", "mlp", "dlrm")
            ],
        ]
        assert len(example["record"]["dense"]) == 13
        assert len(example["record"]["categorical"]) == 26


def test_guide_navigation_and_published_local_targets_exist(recorded):
    _, guide = recorded
    assert len(guide.ids) == len(set(guide.ids))
    for link in guide.links:
        parts = urlsplit(link)
        if parts.scheme or parts.netloc:
            continue
        if parts.path:
            target = ROOT / unquote(parts.path)
            assert target.is_file(), link
            if parts.fragment and target.suffix == ".html":
                linked = Guide(target.read_text(encoding="utf-8"))
                assert parts.fragment in linked.ids, link
        else:
            assert parts.fragment in guide.ids, link
