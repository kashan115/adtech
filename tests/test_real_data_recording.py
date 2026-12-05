"""Keep the connected recording, row lineage and published walkthrough consistent."""

import hashlib
import json
import math
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "artifacts" / "real-data-hybrid-20261012"
TRAINING = ROOT / "artifacts" / "lab1-real-criteo-cpu-20261012"
RECORDING_SOURCE_ARCHIVE = ROOT / "recordings" / "cpu-20261012-source.zip"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lookup(value, pointer):
    for key in pointer.split("."):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


class Guide(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = []
        self.links = []
        self.claims = []
        self.cell = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])
        if "data-k" in attrs:
            assert self.cell is None
            self.cell = (tag, attrs, [])

    def handle_data(self, data):
        if self.cell is not None:
            self.cell[2].append(data)

    def handle_endtag(self, tag):
        if self.cell and tag == self.cell[0]:
            self.claims.append((self.cell[1], "".join(self.cell[2]).strip()))
            self.cell = None


@pytest.fixture(scope="module")
def recording():
    return read(COHORT / "analysis.json")


@pytest.fixture(scope="module")
def guide():
    return Guide((ROOT / "real-data-labs-walkthrough.html").read_text(encoding="utf-8"))


def test_frozen_phases_code_hashes_and_model_lineage(recording):
    recorded_source_hashes = {}
    with ZipFile(RECORDING_SOURCE_ARCHIVE) as archive:
        expected_paths = {
            f"src/adtech_lab/{name}" for name in recording["lab2"]["source_code_sha256"]
        }
        assert {name for name in archive.namelist() if not name.endswith("/")} == expected_paths
        for name in recording["lab2"]["source_code_sha256"]:
            recorded = archive.read(f"src/adtech_lab/{name}")
            recorded_source_hashes[name] = hashlib.sha256(recorded).hexdigest()
    assert recording["lab1"] == read(TRAINING / "analysis.json")
    assert recording["lineage"] == read(COHORT / "lineage.json")
    assert digest(TRAINING / "analysis.json") == recording["lineage"]["training_analysis_sha256"]
    assert recording["lineage"]["azure_resource_operations"] is False
    logistic, mlp, _ = recording["lab1"]["runs"]
    assert recording["lineage"]["ctr_checkpoint_sha256"] == logistic["checkpoint_sha256"]
    assert recording["lab2"]["embedding_checkpoint_sha256"] == mlp["checkpoint_sha256"]
    for number in range(2, 9):
        phase = recording[f"lab{number}"]
        path = COHORT / f"lab{number}" / "analysis.json"
        assert phase == read(path)
        assert digest(path) == recording["phase_sha256"][str(number)]
        for name, expected in phase["source_code_sha256"].items():
            assert recorded_source_hashes[name] == expected, name
    for number in (3, 5, 7):
        assert (
            recording[f"lab{number}"][
                "ctr_checkpoint_sha256" if number == 3 else "checkpoint_sha256"
            ]
            == logistic["checkpoint_sha256"]
        )
    assert recording["lab5"]["gpu_status"] == "NOT RUN"
    assert recording["lab5"]["export"]["triton_status"] == "NOT STARTED"
    assert recording["lab5"]["export"]["tensorrt_status"].startswith("NOT BUILT")


def test_retrieval_identity_ranking_and_auction_formulas(recording):
    retrieved = recording["lab2"]["runs"]["hnsw-256"]["first_user_candidates"]
    ranking = recording["lab3"]
    assert ranking["retrieval_candidate_indices_0_based"] == retrieved
    assert len(retrieved) == len(set(retrieved)) == ranking["candidate_count"] == 100
    expected_mapping = {f"proxy-ad-{index:06d}": index + 1 for index in retrieved}
    assert ranking["candidate_source_rows"] == expected_mapping
    assert {row["ad"]["ad_id"] for row in ranking["candidates"]} == set(expected_mapping)
    values = []
    for row in ranking["candidates"]:
        value = 1000 * row["p_ctr"] * row["ad"]["bid_usd"]
        assert row["expected_cpm_usd"] == pytest.approx(value)
        assert row["advertiser_value_per_impression_usd"] == pytest.approx(
            row["p_ctr"] * row["p_cvr_given_click"] * 50
        )
        values.append(value)
    assert values == sorted(values, reverse=True)
    auction = recording["lab4"]
    second = auction["cases"]["second-price"]
    trace = auction["worked_price"]
    winner, runner = trace["winner"], trace["runner_up"]
    threshold = runner["expected_cpm_usd"] * runner["ad"]["quality"] / winner["ad"]["quality"]
    assert second["clearing_cpm_usd"] == pytest.approx(
        min(winner["expected_cpm_usd"], max(second["floor_cpm_usd"], threshold))
    )
    assert second["winner"] == winner["ad"]["ad_id"] == "proxy-ad-017175"
    assert second["eligible_count"] + len(second["rejected"]) == 100
    assert auction["cases"]["no-fill"]["winner"] is None
    assert auction["cases"]["no-fill"]["clearing_cpm_usd"] is None
    assert auction["cases"]["no-quality"]["winner"] != second["winner"]


def test_feedback_uses_the_observed_holdout_labels(recording):
    feedback = recording["lab6"]
    assert feedback["totals"]["impressions"] == recording["lab1"]["split"]["holdout_rows"]
    assert (
        feedback["totals"]["clicks"]
        == recording["lab1"]["profile"]["label_counts_zero_one"]["holdout"][1]
    )
    assert (
        feedback["event_count"] == feedback["totals"]["impressions"] + feedback["totals"]["clicks"]
    )
    assert feedback["totals"]["conversions"] == 0
    assert (
        feedback["observed_click_rate"]
        == feedback["totals"]["clicks"] / feedback["totals"]["impressions"]
    )
    assert feedback["appended_unique_events"] == feedback["event_count"]
    assert feedback["duplicate_append_insertions"] == 0
    assert feedback["second_consumer_new_applications"] == 0
    assert feedback["consumer_batches"][-1]["backlog"] == 0
    assert feedback["cold_start"]["found"] is False
    assert feedback["after_append_before_consume"]["found"] is False
    for feature, example in zip(
        feedback["sample_features"], read(TRAINING / "examples.json")["examples"], strict=True
    ):
        assert feature["impressions"] == 1
        assert feature["clicks"] == example["observed_click"]
        assert feature["ad_id"] == f"proxy-ad-{example['source_row_1_based'] - 1:06d}"
        assert feature["smoothed_ctr"] == (feature["clicks"] + 1) / (feature["impressions"] + 10)


def test_http_accounting_payloads_faults_and_cleanup(recording):
    runs = [*recording["lab5"]["http"].values(), *recording["lab7"]["scenarios"].values()]
    first_probability = read(TRAINING / "examples.json")["examples"][0][
        "predicted_click_probability"
    ]["logistic"]
    for report in runs:
        assert report["request_source"] == "provided_records"
        assert sum(report["outcomes"].values()) == report["offered_requests"]
        assert report["response_sample_parity_verified"]
        assert report["cleanup"]["all_owned_processes_stopped"]
        assert report["successful_requests_within_slo"] <= report["outcomes"]["ok"]
        assert report["slo_goodput_requests_per_second"] == pytest.approx(
            report["successful_requests_within_slo"] / report["wall_seconds_including_drain"]
        )
        assert report["fraction_offered_successful_within_slo"] == pytest.approx(
            report["successful_requests_within_slo"] / report["offered_requests"]
        )
        for response in report["response_samples"].values():
            assert len(response["probabilities"]) == report["batch_size"]
            assert response["probabilities"][0] == pytest.approx(first_probability, abs=1e-7)
        for sample in report["queue_samples"]:
            for worker in sample["workers"].values():
                if "queue_depth" in worker:
                    assert 0 <= worker["queue_depth"] <= worker["queue_capacity"] == 32
                    assert worker["lifetime_max_queue_depth"] >= worker["queue_depth"]
    batch1 = recording["lab5"]["http"]["1"]["request_payload_sha256"]
    assert all(
        report["request_payload_sha256"] == batch1
        for report in recording["lab7"]["scenarios"].values()
    )
    for name in ("killed-no-breaker", "killed-breaker"):
        report = recording["lab7"]["scenarios"][name]
        assert report["experiment"]["signalled_worker_0_pids"]
        assert 6 <= report["fault_injection"]["invoked_at_elapsed_seconds"] < 7
    for name in ("slow-round-robin", "slow-least-loaded", "killed-no-breaker", "killed-breaker"):
        assert recording["lab7"]["scenarios"][name]["fraction_offered_successful_within_slo"] < 0.99


def test_local_economics_and_stream_arithmetic(recording):
    worksheet = recording["lab8"]
    observed = recording["lab7"]["scenarios"]["one-healthy"]
    assert (
        worksheet["observed_one_worker"]["slo_goodput_requests_per_second"]
        == observed["slo_goodput_requests_per_second"]
    )
    replica = worksheet["replica_arithmetic_exercise"]
    active = math.ceil(
        replica["target_requests_per_second"]
        / (observed["slo_goodput_requests_per_second"] * replica["usable_fraction"])
    )
    assert replica["active_replicas"] == active
    assert replica["provisioned_replicas"] == active + replica["reserved_replicas"]
    hourly = (
        replica["provisioned_replicas"] * replica["assumed_worker_hourly_usd"]
        + replica["assumed_other_hourly_usd"]
    )
    assert replica["hourly_total_usd"] == hourly
    assert replica["usd_per_million_successful_requests"] == hourly * 1_000_000 / (
        replica["target_requests_per_second"] * 3600
    )
    stream = worksheet["stream_arithmetic"]
    rate = stream["assumed_impressions_per_second"] * (1 + recording["lab6"]["observed_click_rate"])
    assert stream["events_per_second"] == rate
    assert stream["decimal_gb_per_day"] == rate * stream["assumed_bytes_per_event"] * 86400 / 1e9


def test_published_queue_examples_match_observed_samples(recording):
    expected = {"slow-round-robin": (27, 27), "slow-least-loaded": (4, 5)}
    for name, maxima in expected.items():
        samples = [
            worker
            for sample in recording["lab7"]["scenarios"][name]["queue_samples"]
            for worker in sample["workers"].values()
            if "queue_depth" in worker
        ]
        assert (
            max(row["queue_depth"] for row in samples),
            max(row["lifetime_max_queue_depth"] for row in samples),
        ) == maxima


def test_walkthrough_displayed_values_match_the_recording(recording, guide):
    documents = {"cohort": recording, "examples": read(TRAINING / "examples.json")}
    assert len(guide.claims) >= 125
    for attrs, text in guide.claims:
        value = lookup(documents[attrs.get("data-doc", "cohort")], attrs["data-k"])
        if "data-divisor" in attrs:
            value /= float(attrs["data-divisor"])
        assert format(value, attrs.get("data-f", "")) == text, attrs
    assert len(guide.ids) == len(set(guide.ids))
    assert all(f"lab{number}" in guide.ids for number in range(1, 9))


def test_walkthrough_local_links_and_fragments_exist(guide):
    for link in guide.links:
        parsed = urlsplit(link)
        if parsed.scheme:
            assert parsed.scheme == "https"
            continue
        path = (
            ROOT / unquote(parsed.path) if parsed.path else ROOT / "real-data-labs-walkthrough.html"
        )
        assert path.is_file(), link
        if parsed.fragment and path.suffix == ".html":
            target = Guide(path.read_text(encoding="utf-8"))
            assert unquote(parsed.fragment) in target.ids, link


def test_local_retained_rows_weights_vectors_and_http_fixture(recording):
    raw = ROOT / "data" / "criteo-kaggle-100k-20261012" / "train.txt"
    if not raw.exists():
        pytest.skip("Raw Criteo rows and weights are intentionally not published")
    torch = pytest.importorskip("torch")
    faiss = pytest.importorskip("faiss")
    from adtech_lab.models import Predictor
    from adtech_lab.real_data_labs import read_records, row_embeddings

    assert digest(raw) == recording["lineage"]["data_sha256"]
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    records, labels = read_records(raw)
    assert labels[80000:].sum() == recording["lab6"]["totals"]["clicks"]
    logistic = Predictor(TRAINING / recording["lineage"]["ctr_checkpoint"])
    assert (
        digest(TRAINING / recording["lineage"]["ctr_checkpoint"])
        == recording["lineage"]["ctr_checkpoint_sha256"]
    )
    candidates = recording["lab3"]["candidates"]
    indices = [
        recording["lab3"]["candidate_source_rows"][row["ad"]["ad_id"]] - 1 for row in candidates
    ]
    np.testing.assert_allclose(
        logistic.predict([records[index] for index in indices]),
        [row["p_ctr"] for row in candidates],
        rtol=1e-6,
        atol=1e-7,
    )
    mlp_checkpoint = TRAINING / recording["lab1"]["runs"][1]["checkpoint"]
    assert digest(mlp_checkpoint) == recording["lineage"]["embedding_checkpoint_sha256"]
    vectors = row_embeddings(Predictor(mlp_checkpoint), records)
    folder = COHORT / "lab2" / "hnsw-256"
    np.testing.assert_allclose(np.load(folder / "ads.npy"), vectors, rtol=1e-6, atol=1e-7)
    query = np.load(folder / "users.npy")[:1]
    index = faiss.read_index(str(folder / "ads.faiss"))
    assert (
        index.search(query, 100)[1][0].tolist()
        == recording["lab2"]["runs"]["hnsw-256"]["first_user_candidates"]
    )
    payload_path = COHORT / "local-request-records.json"
    assert digest(payload_path) == recording["lineage"]["local_request_file_sha256"]
    payload = read(payload_path)
    for batch, report in recording["lab5"]["http"].items():
        request = {"records": payload["records"][: int(batch)]}
        canonical = json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(canonical).hexdigest() == report["request_payload_sha256"]
