import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "recordings" / "rtx4090-20261124"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("evidence", [EVIDENCE, ROOT / "recordings" / "rtx4090-20261204"])
def test_gpu_publication_integrity_and_limited_feature_examples(evidence):
    manifest = read(evidence / "manifest.json")
    for relative, expected in manifest["files_sha256"].items():
        assert hashlib.sha256((evidence / relative).read_bytes()).hexdigest() == expected
    assert len(list(evidence.glob("*/*/inputs.json"))) == 16
    assert len(list(evidence.glob("*/*/outputs.json"))) == 16
    for device in ("cpu", "cuda"):
        inputs = read(evidence / device / "lab1" / "inputs.json")
        assert len(inputs["examples"]) == 3
        assert inputs["attribution"]["license"] == "CC-BY-NC-SA-4.0"
        assert inputs["source"]["rows"] == 100000
    forbidden = {".pt", ".onnx", ".faiss", ".npy", ".db", ".bin"}
    assert not [path for path in evidence.rglob("*") if path.suffix in forbidden]


@pytest.mark.parametrize("evidence", [EVIDENCE, ROOT / "recordings" / "rtx4090-20261204"])
def test_recorded_cuda_execution_same_weights_and_worker_cleanup(evidence):
    cpu = read(evidence / "cpu" / "lab5" / "outputs.json")
    cuda = read(evidence / "cuda" / "lab5" / "outputs.json")
    assert cpu["checkpoint_sha256"] == cuda["checkpoint_sha256"]
    assert cuda["onnxruntime_provider"] == "CUDAExecutionProvider"
    assert cuda["onnxruntime_executed_provider_events"]["CUDAExecutionProvider"] > 0
    assert all(row["cuda_peak_allocated_bytes"] > 0 for row in cuda["torch_probability_forward"])
    for device in ("cpu", "cuda"):
        training = read(evidence / device / "lab1" / "outputs.json")
        assert len(training["runs"]) == 3
        assert all(run["device"] == device for run in training["runs"])
        retrieval = read(evidence / device / "lab2" / "outputs.json")
        ranking = read(evidence / device / "lab3" / "outputs.json")
        assert (
            ranking["retrieval_candidate_indices_0_based"]
            == (retrieval["runs"]["hnsw-256"]["first_user_candidates"])
        )
        workers = read(evidence / device / "lab7" / "outputs.json")
        assert len(workers["scenarios"]) == 8
        for scenario in workers["scenarios"].values():
            assert scenario["cleanup"]["all_owned_processes_stopped"]
            assert scenario["response_sample_parity_verified"]
        for name in ("killed-no-breaker", "killed-breaker"):
            assert workers["scenarios"][name]["experiment"]["signalled_worker_0_pids"]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()
        self.scripts = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self.scripts += 1
        if "id" in attrs:
            self.ids.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.urls.append((tag, attrs[key]))


def test_blog_has_resolvable_local_links_and_no_remote_assets():
    path = ROOT / "blog" / "gpu-ad-platform.html"
    page = path.read_text(encoding="utf-8")
    parser = Links()
    parser.feed(page)
    assert parser.scripts == 0
    assert "{{" not in page
    for tag, url in parser.urls:
        parts = urlsplit(url)
        if parts.scheme or parts.netloc:
            assert tag == "a", f"Remote asset: {url}"
        elif parts.path:
            assert (path.parent / unquote(parts.path)).is_file(), url
        elif parts.fragment:
            assert unquote(parts.fragment) in parser.ids, url
    ET.parse(ROOT / "blog" / "gpu-pipeline.svg")


def test_each_lab_has_an_accessible_offline_workflow_diagram():
    article = (ROOT / "blog" / "gpu-ad-platform.md").read_text(encoding="utf-8")
    diagrams = [
        "lab1-training.svg",
        "lab2-retrieval.svg",
        "lab3-ranking.svg",
        "lab4-auction.svg",
        "lab5-serving.svg",
        "lab6-feedback.svg",
        "lab7-workers.svg",
        "lab8-capacity.svg",
    ]
    for number, name in enumerate(diagrams, start=1):
        section = article.split(f". Lab {number}: ", 1)[1].split("\n## ", 1)[0]
        assert f"]({name})" in section, f"Lab {number} is missing its workflow"
    namespace = {"svg": "http://www.w3.org/2000/svg"}
    for name in ["gpu-pipeline.svg", *diagrams]:
        root = ET.parse(ROOT / "blog" / name).getroot()
        ids = {node.attrib["id"]: node for node in root.iter() if "id" in node.attrib}
        assert root.attrib["role"] == "img"
        for label in root.attrib["aria-labelledby"].split():
            assert "".join(ids[label].itertext()).strip(), f"Empty accessible label in {name}"
        assert root.find("svg:title", namespace) is not None
        assert root.find("svg:desc", namespace) is not None
        assert root.find(".//svg:script", namespace) is None
        assert root.find(".//svg:image", namespace) is None
        for node in root.iter():
            for key, value in node.attrib.items():
                if key.endswith("href"):
                    assert value.startswith("#"), f"External dependency in {name}: {value}"


def test_cpu_gpu_explanation_uses_recorded_latency_and_training_measurements():
    article = (ROOT / "blog" / "gpu-ad-platform.md").read_text(encoding="utf-8")
    metadata = read(ROOT / "blog" / "gpu-ad-platform.evidence.json")
    evidence = ROOT / "recordings" / metadata["run_id"]
    assert (
        metadata["manifest_sha256"]
        == hashlib.sha256((evidence / "manifest.json").read_bytes()).hexdigest()
    )
    rows = {}
    for line in article.splitlines():
        if line.startswith("| "):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) == 3:
                rows[cells[0]] = cells[1:]
    serving = {
        device: read(evidence / device / "lab5" / "outputs.json") for device in ("cpu", "cuda")
    }
    assert rows["Logistic inference, batch 1, median"] == [
        f"{report['torch_probability_forward'][0]['p50_ms']:.2f} ms" for report in serving.values()
    ]
    assert rows["ONNX inference, batch 1, median"] == [
        f"{report[f'onnxruntime_{device}'][0]['p50_ms']:.2f} ms"
        for device, report in serving.items()
    ]
    assert rows["HTTP inference, batch 1, median"] == [
        f"{report['http']['1']['success_latency']['p50_ms']:.2f} ms" for report in serving.values()
    ]
    training = {
        device: read(evidence / device / "lab1" / "outputs.json")["runs"] for device in serving
    }
    for kind in ("mlp", "dlrm"):
        assert rows[f"{kind.upper()} training"] == [
            f"{next(run for run in runs if run['model'] == kind)['training_seconds']:.2f} seconds"
            for runs in training.values()
        ]


def test_blog_builder_rejects_tampered_evidence(tmp_path):
    import importlib.util

    pytest.importorskip("markdown")
    spec = importlib.util.spec_from_file_location(
        "build_gpu_blog", ROOT / "scripts" / "build_gpu_blog.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "files_sha256": {"changed.json": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "changed.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Evidence changed"):
        module.build(tmp_path)


def test_blog_builder_explains_sweep_with_measured_comparisons(tmp_path, monkeypatch):
    import importlib.util

    pytest.importorskip("markdown")
    spec = importlib.util.spec_from_file_location(
        "build_gpu_blog", ROOT / "scripts" / "build_gpu_blog.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "PROJECT", tmp_path)
    evidence = tmp_path / "recordings" / "example"
    shutil.copytree(EVIDENCE, evidence)
    (tmp_path / "blog").mkdir()
    shutil.copyfile(
        ROOT / "blog" / "gpu-ad-platform.template.md",
        tmp_path / "blog" / "gpu-ad-platform.template.md",
    )
    sweep = evidence / "inference-sweep"
    sweep.mkdir()
    report = {
        "input": {"repeats": 3, "iterations": 100, "warmup": 20},
        "resident": [
            {
                "model": "mlp",
                "device": device,
                "batch_size": 256,
                "median_p50_ms": latency,
                "median_examples_per_second": throughput,
            }
            for device, latency, throughput in (("cpu", 2.0, 100000), ("cuda", 1.0, 200000))
        ],
        "http": [],
    }
    (sweep / "outputs.json").write_text(json.dumps(report), encoding="utf-8")
    manifest_path = evidence / "manifest.json"
    manifest = read(manifest_path)
    manifest["files_sha256"][r"inference-sweep\outputs.json"] = hashlib.sha256(
        (sweep / "outputs.json").read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    article, _ = module.build(evidence)
    text = article.read_text(encoding="utf-8")
    assert "| mlp | 256 | 2.0000 | 1.0000 | 100000.0 | 200000.0 | 2.00x |" in text
    metadata = read(tmp_path / "blog" / "gpu-ad-platform.evidence.json")
    assert metadata["run_id"] == "rtx4090-20261124"
    assert metadata["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def test_refreshed_sweep_preserves_parity_and_cleans_up_http_workers():
    sweep = read(ROOT / "recordings" / "rtx4090-20261204" / "inference-sweep" / "outputs.json")
    paired = {}
    for row in sweep["resident"]:
        paired.setdefault((row["model"], row["batch_size"]), {})[row["device"]] = row
        assert row["checkpoint_sha256"] == sweep["input"]["checkpoint_sha256"][row["model"]]
        assert row["max_absolute_error_vs_cpu"] < 1e-4
        assert row["median_examples_per_second"] > 0
        assert all(trial["examples_per_second"] > 0 for trial in row["trials"])
    assert paired
    for devices in paired.values():
        assert devices["cpu"]["checkpoint_sha256"] == devices["cuda"]["checkpoint_sha256"]
    assert max(batch for _, batch in paired) > 64
    assert sweep["input"]["records_are_repeated"] is False
    assert sweep["http"]
    for row in sweep["http"]:
        assert row["checkpoint_sha256"] == sweep["input"]["checkpoint_sha256"]["mlp"]
        assert row["response_sample_parity_verified"]
        assert row["cleanup"]["all_owned_processes_stopped"]
        assert sum(row["outcomes"].values()) == row["offered_requests"]
        assert "queue_samples" not in row
