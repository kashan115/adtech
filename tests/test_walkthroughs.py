import csv
import hashlib
import json
import math
import re
import shlex
from html import unescape
from html.parser import HTMLParser
from pathlib import Path, PureWindowsPath
from urllib.parse import unquote, urlsplit

import pytest

from adtech_lab.cli import build_parser
from adtech_lab.feedback import Event, FeedbackStore

ROOT = Path(__file__).resolve().parents[1]
CPU_GUIDE = ROOT / "lab1-cpu-walkthrough.html"
RETRIEVAL_GUIDE = ROOT / "lab2-cpu-walkthrough.html"
RANKING_GUIDE = ROOT / "lab3-cpu-walkthrough.html"
AUCTION_GUIDE = ROOT / "lab4-cpu-walkthrough.html"
SERVING_GUIDE = ROOT / "lab5-cpu-walkthrough.html"
FEEDBACK_GUIDE = ROOT / "lab6-cpu-walkthrough.html"
DISTRIBUTED_GUIDE = ROOT / "lab7-cpu-walkthrough.html"
AZURE_GUIDE = ROOT / "lab8-azure-walkthrough.html"
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}


class GuideParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.elements = []
        self.codes = []
        self.stack = []
        self.code = None

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))
        if tag not in VOID_TAGS:
            self.stack.append(tag)
        if tag == "code":
            self.code = []

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, f"Unbalanced HTML at </{tag}>"
        self.stack.pop()
        if tag == "code":
            self.codes.append("".join(self.code))
            self.code = None

    def handle_data(self, data):
        if self.code is not None:
            self.code.append(data)


def parse_guide(path):
    parser = GuideParser()
    parser.feed(path.read_text(encoding="utf-8"))
    parser.close()
    assert not parser.stack
    return parser


def table_rows(text, table_id):
    table = re.search(rf'<table id="{table_id}"[^>]*>(.*?)</table>', text, re.DOTALL).group(1)
    body = re.search(r"<tbody>(.*?)</tbody>", table, re.DOTALL).group(1)
    return [
        [
            unescape(re.sub(r"<[^>]+>", "", cell)).strip()
            for cell in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.DOTALL)
        ]
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.DOTALL)
    ]


@pytest.fixture(scope="module")
def cpu_guide():
    return parse_guide(CPU_GUIDE)


@pytest.fixture(scope="module")
def retrieval_guide():
    return parse_guide(RETRIEVAL_GUIDE)


@pytest.fixture(scope="module")
def ranking_guide():
    return parse_guide(RANKING_GUIDE)


@pytest.fixture(scope="module")
def auction_guide():
    return parse_guide(AUCTION_GUIDE)


@pytest.fixture(scope="module")
def serving_guide():
    return parse_guide(SERVING_GUIDE)


@pytest.fixture(scope="module")
def feedback_guide():
    return parse_guide(FEEDBACK_GUIDE)


@pytest.fixture(scope="module")
def distributed_guide():
    return parse_guide(DISTRIBUTED_GUIDE)


@pytest.fixture(scope="module")
def azure_guide():
    return parse_guide(AZURE_GUIDE)


@pytest.fixture(
    scope="module",
    params=[
        CPU_GUIDE,
        RETRIEVAL_GUIDE,
        RANKING_GUIDE,
        AUCTION_GUIDE,
        SERVING_GUIDE,
        FEEDBACK_GUIDE,
        DISTRIBUTED_GUIDE,
        AZURE_GUIDE,
    ],
    ids=[
        "cpu-workshop",
        "retrieval-workshop",
        "ranking-workshop",
        "auction-workshop",
        "serving-workshop",
        "feedback-workshop",
        "distributed-workshop",
        "azure-workshop",
    ],
)
def handbook(
    request,
    cpu_guide,
    retrieval_guide,
    ranking_guide,
    auction_guide,
    serving_guide,
    feedback_guide,
    distributed_guide,
    azure_guide,
):
    return request.param, {
        CPU_GUIDE: cpu_guide,
        RETRIEVAL_GUIDE: retrieval_guide,
        RANKING_GUIDE: ranking_guide,
        AUCTION_GUIDE: auction_guide,
        SERVING_GUIDE: serving_guide,
        FEEDBACK_GUIDE: feedback_guide,
        DISTRIBUTED_GUIDE: distributed_guide,
        AZURE_GUIDE: azure_guide,
    }[request.param]


def test_guide_navigation_and_local_links(handbook):
    path, guide = handbook
    ids = [attrs["id"] for _, attrs in guide.elements if "id" in attrs]
    assert len(ids) == len(set(ids)), "IDs must be unique for navigation and stored checks"
    assert sum(tag == "h1" for tag, _ in guide.elements) == 1
    linked_ids = {path: set(ids)}
    for tag, attrs in guide.elements:
        if "data-search" in attrs:
            assert attrs.get("id"), "Every search result must have a deep link"
        if tag != "a":
            continue
        target = urlsplit(attrs["href"])
        if target.scheme:
            assert target.scheme == "https"
        elif target.path:
            linked = ROOT / unquote(target.path)
            assert linked.is_file(), attrs["href"]
            if linked.suffix == ".html" and target.fragment:
                if linked not in linked_ids:
                    linked_ids[linked] = {
                        value["id"] for _, value in parse_guide(linked).elements if "id" in value
                    }
                assert unquote(target.fragment) in linked_ids[linked], attrs["href"]
        elif target.fragment:
            assert unquote(target.fragment) in ids, attrs["href"]


def test_guide_needs_no_network_to_read(handbook):
    path, guide = handbook
    for tag, attrs in guide.elements:
        if tag in {"script", "img", "iframe", "audio", "video", "source", "embed"}:
            assert "src" not in attrs, f"External resource in <{tag}>"
        if tag == "link":
            assert attrs.get("rel") not in {"stylesheet", "preload", "prefetch"}
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"@import|url\(\s*[\"']?https?://", text)
    assert not re.search(r"\b(?:fetch|XMLHttpRequest|WebSocket)\s*\(", text)


def test_cpu_walkthrough_scope_and_commands(cpu_guide):
    ids = {attrs["id"] for _, attrs in cpu_guide.elements if "id" in attrs}
    assert {
        "start",
        "environment",
        "data",
        "train",
        "quality",
        "speed",
        "memory",
        "predict",
        "artifacts",
        "next",
        "gpu-later",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in cpu_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix) and not line.endswith("--help")
    ]
    assert len(commands) == 4
    smoke, recorded, criteo, later_gpu = commands
    assert all(command.command == "train" for command in commands)
    assert smoke.synthetic and smoke.devices == ["cpu"] and smoke.rows == 4096
    assert recorded.synthetic and recorded.devices == ["cpu"]
    assert (recorded.rows, recorded.epochs, recorded.threads, recorded.iterations) == (
        20000,
        5,
        4,
        1000,
    )
    assert (recorded.buckets, recorded.embedding_dim, recorded.seed) == (1024, 16, 42)
    assert criteo.criteo and criteo.devices == ["cpu"] and criteo.target == "ctr"
    assert later_gpu.synthetic and later_gpu.devices == ["cpu", "cuda"]
    assert later_gpu.rows == recorded.rows and later_gpu.seed == recorded.seed


def test_retrieval_walkthrough_scope_and_commands(retrieval_guide):
    ids = {attrs["id"] for _, attrs in retrieval_guide.elements if "id" in attrs}
    assert {
        "start",
        "input",
        "similarity",
        "indexes",
        "run",
        "environment",
        "output",
        "results",
        "memory",
        "artifacts",
        "practice",
        "next",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in retrieval_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert len(commands) == 3
    smoke, flat, hnsw = commands
    assert all(command.command == "retrieve" and command.backend == "faiss" for command in commands)
    assert (smoke.ads, smoke.users, smoke.queries, smoke.k) == (2000, 100, 100, 10)
    for command in (flat, hnsw):
        assert (command.ads, command.users, command.queries, command.dimensions) == (
            100000,
            10000,
            10000,
            64,
        )
        assert (command.k, command.threads, command.query_batch, command.seed) == (100, 4, 32, 42)
    assert flat.index == "flat"
    assert hnsw.index == "hnsw" and hnsw.ef_search == 128 and hnsw.neighbors == 32


def test_retrieval_examples_distinguish_previews_from_full_inputs(retrieval_guide):
    samples = [
        json.loads(block) for block in retrieval_guide.codes if block.lstrip().startswith("{")
    ]
    assert len(samples) == 2
    query, result = samples
    assert query["total_dimensions"] == 64 and len(query["embedding_first_8"]) == 8
    assert result["candidate_count"] == query["k"] == 100
    assert result["user_id"] == query["user_id"]
    assert result["score_type"] == "cosine_similarity"
    assert result["ef_search"] == 512 and result["exact_top100_overlap"] == 98
    assert len(result["candidates_preview"]) == 2
    assert all(0 <= candidate["ad_row"] < 100000 for candidate in result["candidates_preview"])


def test_ranking_walkthrough_scope_and_commands(ranking_guide):
    ids = {attrs["id"] for _, attrs in ranking_guide.elements if "id" in attrs}
    assert {
        "start",
        "input",
        "models",
        "math",
        "run",
        "environment",
        "output",
        "objectives",
        "speed",
        "artifacts",
        "practice",
        "next",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in ranking_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert len(commands) == 2
    train, rank = commands
    assert train.command == "train" and train.synthetic and train.target == "cvr"
    assert train.models == ["logistic"] and train.devices == ["cpu"]
    assert (train.rows, train.epochs, train.batch_size, train.threads, train.buckets) == (
        20000,
        5,
        256,
        4,
        1024,
    )
    assert (train.seed, train.iterations, train.warmup) == (43, 1000, 100)
    assert rank.command == "rank" and rank.candidates == 100 and rank.seed == 314159
    assert rank.retrieval_report and rank.ctr_checkpoint and rank.cvr_checkpoint


def test_ranking_examples_keep_targets_units_and_shapes_explicit(ranking_guide):
    samples = [json.loads(code) for code in ranking_guide.codes if code.lstrip().startswith("{")]
    assert len(samples) == 2
    request, output = samples
    candidate = request["candidate_preview"]
    assert request["candidate_count"] == output["ranking_population"] == 100
    assert request["user_id"] == output["user_id"]
    assert candidate["ad_id"] == output["ad_id"] == "ad-078834"
    assert candidate["dense_fields"] == 13 and len(candidate["dense_first_3"]) == 3
    assert candidate["categorical_fields"] == 26 and len(candidate["categorical_first_3"]) == 3
    assert candidate["billing"] == "cpc" and candidate["bid_usd"] > 0
    assert 0 <= output["p_ctr"] <= 1 and 0 <= output["p_cvr_given_click"] <= 1
    assert output["p_conversion_per_impression"] == pytest.approx(
        output["p_ctr"] * output["p_cvr_given_click"], abs=1e-6
    )
    assert (
        output["rank_retrieval"],
        output["rank_ctr"],
        output["rank_seller"],
        output["rank_advertiser"],
    ) == (
        1,
        63,
        22,
        47,
    )
    assert output["auction_run"] is False


def test_auction_walkthrough_scope_and_commands(auction_guide):
    ids = {attrs["id"] for _, attrs in auction_guide.elements if "id" in attrs}
    assert {
        "start",
        "input",
        "eligibility",
        "quality",
        "pricing",
        "output",
        "run",
        "environment",
        "experiments",
        "edge-cases",
        "speed",
        "artifacts",
        "practice",
        "next",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in auction_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert len(commands) == 5
    assert all(command.command == "auction" and command.country == "US" for command in commands)
    assert all(command.candidates == "$candidatesPath" for command in commands)
    assert all(command.score_increment == 0 for command in commands)
    assert [
        (command.rule, command.floor_cpm, command.quality_exponent) for command in commands
    ] == [
        ("first-price", 1, 1),
        ("second-price", 1, 1),
        ("second-price", 1, 3),
        ("second-price", 700, 1),
        ("second-price", 1000, 1),
    ]
    assert len({command.output for command in commands}) == 5


def test_auction_examples_distinguish_input_preview_and_converted_price(auction_guide):
    samples = [json.loads(code) for code in auction_guide.codes if code.lstrip().startswith("{")]
    assert len(samples) == 2
    request, result = samples
    candidate = request["candidate_preview"]
    assert request["candidate_count"] == result["eligible_count"] + result["rejected_count"] == 100
    assert request["configuration"]["score_increment"] == 0
    assert request["configuration"]["rule"] == result["rule"] == "second-price"
    assert candidate["ad"]["ad_id"] == result["winner"] == "ad-035871"
    assert candidate["ad"]["billing"] == "cpc"
    assert candidate["ad"]["user_impressions"] < candidate["ad"]["frequency_cap"]
    assert candidate["expected_cpm_usd"] == pytest.approx(
        1000 * candidate["p_ctr"] * candidate["ad"]["bid_usd"], abs=0.001
    )
    assert result["price_per_impression_usd"] == pytest.approx(
        result["clearing_cpm_usd"] / 1000, abs=1e-6
    )
    assert (
        result["floor_cpm_usd"] <= result["clearing_cpm_usd"] <= result["winner_unadjusted_cpm_usd"]
    )
    assert result["rejected_preview"] == {"ad-069166": ["frequency_cap"]}
    assert "not real CPC/CPA billing" in result["settlement"]


def test_serving_walkthrough_scope_and_commands(serving_guide):
    ids = {attrs["id"] for _, attrs in serving_guide.elements if "id" in attrs}
    assert {
        "start",
        "environment",
        "input",
        "preprocessing",
        "output",
        "run",
        "cpu-speed",
        "http-speed",
        "batching",
        "errors",
        "gpu-next",
        "artifacts",
        "practice",
        "next",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in serving_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert [command.command for command in commands] == ["serve", "load", "export", "serve"]
    cpu, load, export, gpu = commands
    assert cpu.checkpoint == gpu.checkpoint == export.checkpoint == "$checkpoint"
    assert cpu.device == "cpu" and gpu.device == "cuda"
    assert cpu.host == "127.0.0.1" and cpu.port == 8015
    assert (cpu.threads, cpu.max_queue, cpu.timeout_ms) == (1, 32, 1000)
    assert load.urls == ["http://127.0.0.1:8015"] and load.protocol == "torch"
    assert load.batch_sizes == [1, 8, 32, 64]
    assert (load.duration, load.rate, load.concurrency, load.timeout, load.slo_ms) == (
        10,
        100,
        16,
        2,
        100,
    )
    assert load.circuit_failures == 0 and load.output == "$loadOutput"
    assert export.max_batch == 64 and export.queue_delay_us == 200
    text = SERVING_GUIDE.read_text(encoding="utf-8")
    assert all(
        phrase in text
        for phrase in ("TensorRT NOT BUILT", "Triton NOT STARTED", "CPUExecutionProvider")
    )


def test_serving_json_examples_are_complete_raw_request_and_probability(serving_guide):
    samples = [json.loads(code) for code in serving_guide.codes if code.lstrip().startswith("{")]
    assert len(samples) == 2
    request, response = samples
    assert len(request["records"]) == len(response["probabilities"]) == 1
    record = request["records"][0]
    assert set(record) == {"dense", "categorical"}
    assert len(record["dense"]) == 13 and len(record["categorical"]) == 26
    assert all(isinstance(value, (int, float)) for value in record["dense"])
    assert all(isinstance(value, str) or value is None for value in record["categorical"])
    assert 0 <= response["probabilities"][0] <= 1
    assert response["model_version"] == "ctr_mlp_cpu.pt"
    assert response["queue_ms"] >= 0 and response["service_ms"] > 0


def test_feedback_walkthrough_scope_and_commands(feedback_guide):
    ids = {attrs["id"] for _, attrs in feedback_guide.elements if "id" in attrs}
    assert {
        "start",
        "environment",
        "input",
        "flow",
        "output",
        "run",
        "replay",
        "ordering",
        "recovery",
        "freshness",
        "learning",
        "kafka",
        "artifacts",
        "practice",
        "next",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in feedback_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert [command.operation for command in commands] == [
        "publish",
        "show",
        "consume",
        "show",
        "consume",
        "show",
        "consume",
    ]
    assert all(command.command == "feedback" for command in commands)
    assert all(command.transport == "sqlite" and command.database == "$db" for command in commands)
    assert all(command.user_id == "user-0" and command.ad_id == "ad-035871" for command in commands)
    assert len({command.output for command in commands}) == 7
    assert (commands[0].impressions, commands[0].seed) == (100, 42)
    assert [c.max_events for c in commands if c.operation == "consume"] == [25, 10000, 10000]
    text = FEEDBACK_GUIDE.read_text(encoding="utf-8")
    assert all(
        phrase in text
        for phrase in (
            "Kafka NOT RUN",
            "No model retraining",
            "No automatic inference integration",
            "at-least-once transport with idempotent feature effects",
            "os._exit(73)",
        )
    )


def test_feedback_json_examples_match_saved_events_and_outputs(feedback_guide, tmp_path):
    samples = [json.loads(code) for code in feedback_guide.codes if code.lstrip().startswith("{")]
    assert len(samples) == 3
    preview, cold, final = samples
    folder = ROOT / "artifacts" / "lab6-cpu-office-20261009"
    saved_events = json.loads((folder / "events.json").read_text())["events"]
    assert len(saved_events) == 119
    assert len(preview["events"]) == 3
    assert all(event in saved_events for event in preview["events"])
    assert [event["event_type"] for event in preview["events"]] == [
        "impression",
        "click",
        "conversion",
    ]
    assert len({event["impression_id"] for event in preview["events"]}) == 1
    assert len({event["event_id"] for event in preview["events"]}) == 3
    assert cold == json.loads((folder / "02-before-consume.json").read_text())
    assert final == json.loads((folder / "06-after-consume.json").read_text())
    assert cold["features"]["found"] is False
    assert final["features"]["smoothed_ctr"] == pytest.approx(19 / 110)
    with FeedbackStore(tmp_path / "example.sqlite") as store:
        store.append([Event(**value) for value in preview["events"]])
        assert store.consume() == {"read": 3, "applied": 3, "offset": 3, "backlog": 0}
        features = store.features("user-0", "ad-035871")
        assert [features[key] for key in ("impressions", "clicks", "conversions")] == [1, 1, 1]


def test_feedback_visible_tables_match_recorded_evidence():
    text = FEEDBACK_GUIDE.read_text(encoding="utf-8")
    folder = ROOT / "artifacts" / "lab6-cpu-office-20261009"
    evidence = json.loads((folder / "analysis.json").read_text())

    def rows(table_id):
        return table_rows(text, table_id)

    assert {row[0]: int(row[1]) for row in rows("table-counts")} == (
        evidence["baseline"]["final"]["rows"]
    )
    for row, index in zip(rows("baseline-results"), [1, 2, 4, 6], strict=True):
        report = evidence["baseline"]["stages"][index]["report"]
        features = report["features"]
        assert list(map(int, row[3:6])) == [
            features[key] for key in ("impressions", "clicks", "conversions")
        ]
        assert row[6] == f"{features['smoothed_ctr'] * 100:.2f}%"
        if "consumer" in report:
            consumer = report["consumer"]
            assert row[1] == f"{consumer['read']} / {consumer['applied']}"
            assert row[2] == f"{consumer['offset']} / {consumer['backlog']}"
        else:
            assert row[2] == "0* / 119"
    for row, case in zip(rows("ordering-results"), evidence["ordering"]["orders"], strict=True):
        assert row[1:] == [
            str(tuple(step["features"][k] for k in ("impressions", "clicks", "conversions")))
            for step in case["steps"]
        ]
    replay_rows = rows("replay-results")
    replay = evidence["baseline"]["replay"]
    assert int(replay_rows[0][1]) == replay["inserted"] == 0
    assert replay_rows[1][2] == (
        f"{replay['new_cursor']['read']} / {replay['new_cursor']['applied']}"
    )
    rebuilt = evidence["baseline"]["rebuild"]["consumer"]
    assert replay_rows[2][2] == f"{rebuilt['read']} / {rebuilt['applied']}"
    duplicates = evidence["ordering"]["new_ids_same_stages"]
    assert int(replay_rows[3][1]) == duplicates["inserted"]
    assert replay_rows[3][2] == (
        f"{duplicates['consumer']['read']} / {duplicates['consumer']['applied']}"
    )


def test_distributed_walkthrough_scope_and_commands(distributed_guide):
    ids = {attrs["id"] for _, attrs in distributed_guide.elements if "id" in attrs}
    assert {
        "start",
        "environment",
        "topology",
        "input",
        "output",
        "results",
        "accounting",
        "slow",
        "failure",
        "queues",
        "run",
        "production",
        "artifacts",
        "practice",
        "next",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in distributed_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert len(commands) == 3
    for command in commands:
        assert command.command == "distributed"
        assert command.checkpoint == "$checkpoint" and command.device == "cpu"
        assert (command.workers, command.duration, command.rate) == (2, 5, 100)
        assert (command.batch_size, command.max_queue, command.concurrency) == (1, 32, 64)
        assert (command.timeout, command.slo_ms) == (0.5, 100)
    healthy, slow, failed = commands
    assert [c.base_port for c in commands] == [8660, 8662, 8664]
    assert [c.output for c in commands] == ["$healthyOutput", "$slowOutput", "$failedOutput"]
    assert [c.policy for c in commands] == ["least-loaded", "least-loaded", "round-robin"]
    assert [c.circuit_failures for c in commands] == [0, 0, 3]
    assert healthy.slow_worker_ms == 0 and slow.slow_worker_ms == 200
    assert failed.kill_worker_after == 2
    text = DISTRIBUTED_GUIDE.read_text(encoding="utf-8")
    assert all(
        phrase in text
        for phrase in (
            "GPU NOT RUN",
            "Multi-node NOT RUN",
            "No worker restart or failback",
            "client-observed",
            "same default GPU",
        )
    )
    regions = [attrs for _, attrs in distributed_guide.elements if attrs.get("role") == "region"]
    assert len(regions) == 9
    assert all(attrs.get("tabindex") == "0" and attrs.get("aria-label") for attrs in regions)
    assert (
        sum(
            tag == "a" and attrs.get("href", "").startswith("#")
            for tag, attrs in distributed_guide.elements
        )
        == 13
    )
    assert not any(tag == "script" for tag, _ in distributed_guide.elements)


def test_distributed_examples_match_actual_payload_prediction_and_cli(distributed_guide):
    folder = ROOT / "artifacts" / "lab7-cpu-office-20261009"
    samples = [
        json.loads(code) for code in distributed_guide.codes if code.lstrip().startswith("{")
    ]
    assert len(samples) == 3
    request, prediction, console = samples
    assert request == json.loads((folder / "request-batch-1.json").read_text())
    assert len(request["records"]) == 1
    record = request["records"][0]
    assert set(record) == {"dense", "categorical"}
    assert len(record["dense"]) == 13 and len(record["categorical"]) == 26
    healthy = json.loads((folder / "02-two-healthy" / "distributed.json").read_text())
    assert prediction == healthy["response_samples"][healthy["workers"][0]["url"]]
    assert (
        prediction["probabilities"]
        == json.loads((folder / "expected-probabilities.json").read_text())["probabilities"]
    )
    assert console == json.loads((folder / "08-killed-circuit" / "cli.stdout.json").read_text())


def test_distributed_visible_measurements_match_recorded_reports():
    text = DISTRIBUTED_GUIDE.read_text(encoding="utf-8")
    folder = ROOT / "artifacts" / "lab7-cpu-office-20261009"
    analysis = json.loads((folder / "analysis.json").read_text())
    summaries, runs = analysis["summaries"], analysis["runs"]
    assert len(summaries) == len(runs) == 8
    assert sum(row["offered_requests"] for row in summaries) == 36000
    for row, saved in zip(table_rows(text, "experiment-results"), summaries, strict=True):
        assert row == [
            saved["label"],
            str(saved["offered_rate"]),
            f"{saved['successes']} / {saved['offered_requests']}",
            f"{saved['successful_qps']:.2f}",
            f"{saved['goodput_qps']:.2f}",
            f"{saved['on_time_percent']:.2f}%",
            f"{saved['p99_ms']:.2f}",
            str(saved["largest_reported_queue_peak"]),
        ]
    statuses = ("ok", "http_429", "http_504", "timeout", "transport_error", "client_admission_drop")
    for row, run, summary in zip(
        table_rows(text, "outcome-results"), runs[2:], summaries[2:], strict=True
    ):
        assert row[0] == summary["label"]
        assert set(run["outcomes"]) <= set(statuses)
        assert list(map(int, row[1:])) == [run["outcomes"].get(status, 0) for status in statuses]
        assert sum(map(int, row[1:])) == summary["offered_requests"]
    for row, run, summary in zip(
        table_rows(text, "slow-results"), runs[4:6], summaries[4:6], strict=True
    ):
        slow, fast = run["workers"]
        assert row[0] == run["parameters"]["policy"].capitalize()
        assert row[1:] == [
            f"{slow['sent']} / {fast['sent']}",
            f"{slow['succeeded']} / {slow['failed']}",
            f"{summary['within_slo']} / {summary['offered_requests']}",
            str(run["queue_evidence"][0]["largest_reported_lifetime_queue_peak"]),
            str(run["queue_evidence"][0]["ready_after_load"]).lower(),
        ]
    for row, run, summary in zip(
        table_rows(text, "failure-results"), runs[6:], summaries[6:], strict=True
    ):
        failed, survivor = run["workers"]
        threshold = run["parameters"]["circuit_failures"]
        assert row[0] == (f"{threshold} failures" if threshold else "0: disabled")
        assert row[1:] == [
            f"{run['fault_injection']['invoked_at_elapsed_seconds']:.6f}",
            f"{failed['sent']} / {failed['failed']}",
            str(survivor["succeeded"]),
            f"{summary['within_slo']} / {summary['offered_requests']}",
            str(failed["circuit_opens"]),
        ]
    for row, (run_index, worker_index) in zip(
        table_rows(text, "queue-results"),
        [(0, 0), (2, 0), (3, 0), (3, 1), (4, 0), (5, 0)],
        strict=True,
    ):
        queue = runs[run_index]["queue_evidence"][worker_index]
        assert row[0] == f"{summaries[run_index]['label']} / worker {worker_index}"
        assert int(row[1]) == queue["sampled_peak_queue_depth"]
        assert int(row[2]) == queue["final_snapshot"]["lifetime_max_queue_depth"]


def test_distributed_recorded_provenance_and_counting():
    folder = ROOT / "artifacts" / "lab7-cpu-office-20261009"
    analysis = json.loads((folder / "analysis.json").read_text())
    assert analysis["status"] == "complete"
    assert analysis["sources_unchanged_during_run"] and analysis["prior_artifacts_unchanged"]
    for relative, expected in analysis["artifact_sha256"].items():
        path = folder.joinpath(*PureWindowsPath(relative).parts)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    for run, summary in zip(analysis["runs"], analysis["summaries"], strict=True):
        report = json.loads(folder.joinpath(*PureWindowsPath(run["report"]).parts).read_text())
        offered = report["offered_requests"]
        assert sum(report["outcomes"].values()) == offered
        assert report["cleanup"]["all_owned_processes_stopped"]
        assert summary["within_slo"] == report["successful_requests_within_slo"]
        assert summary["within_slo"] + summary["late_successes"] == summary["successes"]
        assert report["slo_goodput_requests_per_second"] == pytest.approx(
            summary["within_slo"] / report["wall_seconds_including_drain"]
        )
        assert summary["on_time_percent"] == pytest.approx(100 * summary["within_slo"] / offered)


def test_azure_walkthrough_scope_accessibility_and_commands(azure_guide):
    ids = {attrs["id"] for _, attrs in azure_guide.elements if "id" in attrs}
    assert {
        "start",
        "architecture",
        "network",
        "input",
        "output",
        "results",
        "units",
        "resilience",
        "economics",
        "feedback",
        "training",
        "observability",
        "evidence",
        "run",
        "deployment",
        "practice",
        "artifacts",
        "references",
    } <= ids
    parser = build_parser()
    prefix = r".\.venv\Scripts\adlab.exe "
    commands = [
        parser.parse_args(shlex.split(line[len(prefix) :], posix=False))
        for block in azure_guide.codes
        for line in block.splitlines()
        if line.startswith(prefix)
    ]
    assert len(commands) == 4
    for command in commands:
        assert command.command == "capacity"
        assert command.target_qps == 10000 and command.headroom == 0.7
        assert (command.gpu_hourly_cost, command.other_hourly_cost) == (3, 5)
    assert [c.output for c in commands] == [
        "$baselinePath",
        "$quietPath",
        "$nodePath",
        "$invalidPath",
    ]
    assert [c.qps_per_gpu for c in commands] == [2000, 2000, 2000, 0]
    assert [c.successful_qps for c in commands] == [10000, 1000, 10000, 10000]
    assert [c.failures for c in commands] == [1, 1, 4, 1]
    text = AZURE_GUIDE.read_text(encoding="utf-8")
    assert all(
        phrase in text
        for phrase in (
            "Azure deployment NOT RUN",
            "GPU benchmark NOT RUN",
            "hypothetical",
            "not an Azure purchase recommendation",
            "preview",
            "successful-only p99",
            "No Azure IaC generated",
            "one logical partition key in a container",
            "Adding stage p99s does not calculate the end-to-end p99",
            "Lab 7 serving did not read Lab 6 online features",
        )
    )
    regions = [attrs for _, attrs in azure_guide.elements if attrs.get("role") == "region"]
    assert len(regions) == 11
    assert all(attrs.get("tabindex") == "0" and attrs.get("aria-label") for attrs in regions)
    assert all(
        attrs.get("scope") in {"col", "row"} for tag, attrs in azure_guide.elements if tag == "th"
    )
    assert sum(tag == "details" for tag, _ in azure_guide.elements) >= 20
    assert not any(tag in {"script", "iframe", "link"} for tag, _ in azure_guide.elements)
    assert "url(" not in text and "@import" not in text
    assert "details::details-content" in text and "@media print" in text


def test_azure_complete_examples_match_saved_input_and_cli(azure_guide):
    folder = ROOT / "artifacts" / "lab8-local-office-20261009"
    examples = [json.loads(code) for code in azure_guide.codes if code.lstrip().startswith("{")]
    assert len(examples) == 2
    parameters, console = examples
    saved_input = json.loads((folder / "01-baseline" / "input.json").read_text())
    assert parameters == saved_input["parameters"]
    assert console == json.loads((folder / "01-baseline" / "console.json").read_text())
    assert {key: value for key, value in console.items() if key != "report"} == json.loads(
        (folder / "01-baseline" / "capacity.json").read_text()
    )
    design = json.loads((folder / "design-inputs.json").read_text())
    assert parameters == design["baseline_parameters"]
    text = AZURE_GUIDE.read_text(encoding="utf-8")
    assert [row[0] for row in table_rows(text, "capacity-inputs")] == list(parameters)


def test_azure_capacity_table_matches_all_recorded_scenarios():
    folder = ROOT / "artifacts" / "lab8-local-office-20261009"
    analysis = json.loads((folder / "analysis.json").read_text())
    text = AZURE_GUIDE.read_text(encoding="utf-8")
    assert analysis["valid_scenarios"] == len(analysis["summaries"]) == 10
    with (folder / "summary.csv").open(newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    for row, saved, csv_row in zip(
        table_rows(text, "capacity-results"), analysis["summaries"], csv_rows, strict=True
    ):
        usable = saved["hypothetical_qps_per_gpu"] * saved["usable_fraction"]
        active, reserve = saved["active_gpus"], saved["reserve_gpus"]
        assert row == [
            saved["label"],
            f"{saved['target_qps']:,}",
            f"{usable:,.0f}",
            f"{active} + {reserve} = {saved['provisioned_gpus']}",
            f"{saved['successful_qps_for_cost']:,} / {saved['on_time_qps_for_cost']:,}",
            f"{saved['hourly_usd']:,.2f}",
            f"{saved['usd_per_million_successful_requests']:.4f}",
            f"{saved['usd_per_million_on_time_requests']:.4f}",
        ]
        assert csv_row == {key: str(value) for key, value in saved.items()}
        assert active == math.ceil(saved["target_qps"] / usable)
        assert saved["provisioned_gpus"] == active + reserve
        report = json.loads(folder.joinpath(*PureWindowsPath(saved["report"]).parts).read_text())
        inputs = report["inputs"]
        hourly = saved["provisioned_gpus"] * inputs["gpu_hourly_cost_usd"]
        hourly += inputs["other_hourly_cost_usd"]
        assert saved["hourly_usd"] == report["hourly_total_usd"] == hourly
        assert saved["usd_per_million_successful_requests"] == pytest.approx(
            hourly * 1_000_000 / (saved["successful_qps_for_cost"] * 3600)
        )
        assert saved["usd_per_million_on_time_requests"] == pytest.approx(
            hourly * 1_000_000 / (saved["on_time_qps_for_cost"] * 3600)
        )
        assert 0 < saved["on_time_qps_for_cost"] <= saved["successful_qps_for_cost"]


def test_azure_failure_domains_and_deadline_budget_match_worksheets():
    folder = ROOT / "artifacts" / "lab8-local-office-20261009"
    domains = json.loads((folder / "failure-domains.json").read_text())
    design = json.loads((folder / "design-inputs.json").read_text())
    text = AZURE_GUIDE.read_text(encoding="utf-8")
    assert len(domains["cases"]) == 6
    usable = domains["usable_qps_per_gpu"]
    target = design["baseline_parameters"]["target_qps"]
    for row, case in zip(table_rows(text, "failure-results"), domains["cases"], strict=True):
        placement = case["ready_gpu_workloads_by_domain"]
        total, loss = sum(placement), max(placement)
        survivors = total - loss
        capacity = survivors * usable
        assert row == [
            case["label"],
            str(total),
            str(loss),
            str(survivors),
            f"{capacity:,.0f}",
            "Yes" if capacity >= target else "No",
        ]
        assert total == case["ready_gpu_workloads"]
        assert loss == case["largest_domain_loss"]
        assert survivors == case["surviving_gpu_workloads"]
        assert capacity == case["surviving_usable_qps"]
        assert case["meets_steady_state_target"] == (capacity >= target)
    nodes = domains["whole_node_plan"]
    assert nodes["provisioned_nodes"] == (
        math.ceil(nodes["active_gpu_equivalents_needed"] / nodes["gpus_per_node"])
        + nodes["tolerated_node_failures"]
    )
    assert nodes["provisioned_gpus"] == nodes["provisioned_nodes"] * nodes["gpus_per_node"]
    assert nodes["remaining_gpus_after_node_loss"] * usable >= target
    zones = domains["balanced_zone_plan"]
    count = zones["minimum_gpu_equivalents_before_vm_rounding"]
    assert (count - math.ceil(count / zones["zones"])) * usable >= target
    assert (count - 1 - math.ceil((count - 1) / zones["zones"])) * usable < target
    assert table_rows(text, "latency-budget") == [
        [stage["stage"], str(stage["budget_ms"])] for stage in design["latency_budget"]
    ]
    assert sum(stage["budget_ms"] for stage in design["latency_budget"]) == 100


def test_azure_ranking_and_stream_values_have_consistent_units():
    folder = ROOT / "artifacts" / "lab8-local-office-20261009"
    worksheet = json.loads((folder / "workload-and-stream.json").read_text())
    text = AZURE_GUIDE.read_text(encoding="utf-8")
    ranking, stream = worksheet["ranking"], worksheet["stream"]
    opportunities = ranking["opportunities_per_second"]
    candidates, models = ranking["candidates_per_opportunity"], ranking["separate_models"]
    pairs = opportunities * candidates
    calls = math.ceil(candidates / ranking["max_batch_per_model_call"]) * models
    corrected_qps = ranking["candidate_pairs_per_second_per_gpu_in_unit_trap"] / candidates
    assert ranking["candidate_pairs_per_second"] == pairs
    assert ranking["scalar_model_scores_per_second"] == pairs * models
    assert ranking["calls_per_opportunity_without_cross_request_batching"] == calls
    assert ranking["model_http_calls_per_second_without_cross_request_batching"] == (
        opportunities * calls
    )
    assert ranking["complete_opportunities_per_second_per_gpu_in_unit_trap"] == corrected_qps
    assert [row[1] for row in table_rows(text, "ranking-units")] == [
        f"{value:,.0f}"
        for value in (
            opportunities,
            pairs,
            pairs * models,
            calls,
            opportunities * calls,
            corrected_qps,
        )
    ]
    impressions = stream["impressions_per_second"]
    clicks = impressions * stream["click_probability"]
    conversions = clicks * stream["conversion_probability_given_click"]
    events = impressions + clicks + conversions
    byte_rate = events * stream["mean_event_payload_bytes"]
    daily_gb = byte_rate * 86400 / 1_000_000_000
    retained_gb = daily_gb * stream["retention_days"]
    consumer_mb = byte_rate * stream["full_stream_consumer_groups"] / 1_000_000
    assert stream["clicks_per_second"] == clicks
    assert stream["conversions_per_second"] == conversions
    assert stream["events_per_second"] == events
    assert stream["raw_payload_bytes_per_second"] == byte_rate
    assert stream["raw_payload_decimal_gb_per_day"] == daily_gb
    assert stream["raw_retained_payload_decimal_gb"] == pytest.approx(retained_gb, rel=1e-12)
    assert stream["aggregate_consumer_payload_decimal_mb_per_second"] == consumer_mb
    assert [row[1] for row in table_rows(text, "stream-results")] == [
        f"{impressions:,.0f}",
        f"{clicks:,.0f}",
        f"{conversions:,.0f}",
        f"{events:,.0f}",
        f"{byte_rate / 1_000_000:.2f}",
        f"{daily_gb:,.3f}",
        f"{retained_gb:,.3f}",
        f"{consumer_mb:.2f}",
    ]
    assert stream["raw_payload_decimal_mb_per_second"] == byte_rate / 1_000_000


def test_azure_prior_cpu_examples_are_not_new_measurements():
    folder = ROOT / "artifacts" / "lab8-local-office-20261009"
    prior = json.loads((folder / "prior-cpu-evidence.json").read_text())
    original = json.loads(ROOT.joinpath(*PureWindowsPath(prior["source"]).parts).read_text())
    assert prior["summaries"] == original["summaries"]
    assert "Previously recorded CPU" in prior["scope"]
    assert prior["slo_ms"] == 100 and prior["target_on_time_offered_percent"] == 99
    assert sum(row["offered_requests"] for row in prior["summaries"]) == 36000
    text = AZURE_GUIDE.read_text(encoding="utf-8")
    for row, saved in zip(table_rows(text, "prior-cpu-results"), prior["summaries"], strict=True):
        percent = 100 * saved["within_slo"] / saved["offered_requests"]
        precision = 4 if 0 < percent < 0.1 else 2
        assert row == [
            saved["label"],
            f"{saved['offered_requests']:,}",
            f"{saved['within_slo']:,}",
            f"{percent:.{precision}f}",
            f"{saved['p99_ms']:,.2f}",
        ]


def test_azure_recorded_outputs_errors_and_provenance():
    folder = ROOT / "artifacts" / "lab8-local-office-20261009"
    analysis = json.loads((folder / "analysis.json").read_text())
    assert analysis["status"] == "complete"
    scope = analysis["scope"]
    assert scope["azure_resources_created"] == scope["inference_servers_started"] == 0
    assert all(
        scope[key] is False
        for key in (
            "azure_authenticated",
            "azure_deployment_validated",
            "gpu_used",
            "training_run",
        )
    )
    assert len(analysis["artifact_sha256"]) == 41
    for base, name in ((folder, "artifact_sha256"), (ROOT, "prior_artifact_sha256")):
        for relative, digest in analysis[name].items():
            path = base.joinpath(*PureWindowsPath(relative).parts)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, relative
    assert len(analysis["source_sha256"]) == 6
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in analysis["source_sha256"].values())
    parser = build_parser()
    for summary in analysis["summaries"]:
        case = folder / summary["scenario"]
        recorded_input = json.loads((case / "input.json").read_text())
        parsed = parser.parse_args(recorded_input["argv"][3:])
        assert parsed.command == "capacity"
        for key, value in recorded_input["parameters"].items():
            assert getattr(parsed, key) == value
        console = json.loads((case / "console.json").read_text())
        assert console.pop("report") == parsed.output
        assert console == json.loads((case / "capacity.json").read_text())
    invalid = sorted((folder / "invalid").glob("*.json"))
    assert len(invalid) == analysis["rejected_invalid_inputs"] == 6
    for path in invalid:
        rejected = json.loads(path.read_text())
        assert rejected["exit_code"] == 2
        assert rejected["stdout"] == "" and rejected["stderr"]
        assert rejected["report_created"] is False
        assert not (folder / "invalid" / f"{rejected['scenario']}-capacity.json").exists()
