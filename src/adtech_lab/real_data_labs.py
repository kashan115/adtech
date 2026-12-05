"""Replay the eight labs with real Criteo features and explicit simulated business fields."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from adtech_lab.auction import Ad, ineligibility_reasons, run_auction
from adtech_lab.capacity import estimate_capacity
from adtech_lab.common import environment, latency_summary, read_json, write_json
from adtech_lab.criteo_experiment import file_sha256
from adtech_lab.data import Record
from adtech_lab.feedback import Event, FeedbackStore
from adtech_lab.models import MLPCTR, Predictor, ProbabilityModel, resolve_device
from adtech_lab.ranking import rank_candidates
from adtech_lab.retrieval import benchmark_retrieval
from adtech_lab.training import benchmark_model

BATCHES = (1, 8, 32, 64)
SCOPE = {
    "real": ["Criteo impression feature rows", "observed click labels", "trained CTR weights"],
    "simulated": [
        "candidate IDs stand for feature rows, not identified real ads",
        "query vectors are noisy learned row representations, not real users",
        "CPC bids, quality, countries, budgets and frequency counts",
        "conditional CVR assumptions; Criteo has no conversion labels",
        "feedback identities and replay timestamps, not historical identities/timestamps",
    ],
    "not_executed": ["Azure resource operations", "TensorRT engine build", "Triton server"],
    "license": "Criteo data-derived artifacts: CC-BY-NC-SA-4.0; educational noncommercial use",
    "business_boundary": (
        "This is a connected mechanics demonstration, not live ad targeting, "
        "a relevance benchmark, a calibrated auction, or measured business lift."
    ),
}


def phase_metadata() -> dict:
    names = (
        "real_data_labs.py",
        "retrieval.py",
        "ranking.py",
        "auction.py",
        "data.py",
        "models.py",
        "loadgen.py",
        "distributed.py",
        "exporting.py",
        "feedback.py",
        "capacity.py",
        "common.py",
    )
    return {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "scope": SCOPE,
        "source_code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in names},
    }


def verify_training(data_dir: Path, training_dir: Path) -> dict:
    analysis = read_json(training_dir / "analysis.json")
    source = read_json(data_dir / "source.json")
    if file_sha256(data_dir / "train.txt") != source["sample_sha256"]:
        raise ValueError("The local Criteo prefix does not match its source receipt")
    if source["sample_sha256"] != analysis["source"]["sample_sha256"]:
        raise ValueError("The training recording used a different dataset")
    runs = {run["model"]: run for run in analysis["runs"]}
    for kind in ("logistic", "mlp"):
        if file_sha256(training_dir / runs[kind]["checkpoint"]) != runs[kind]["checkpoint_sha256"]:
            raise ValueError(f"The {kind} checkpoint does not match the training recording")
    return analysis


def read_records(path: Path) -> tuple[list[Record], np.ndarray]:
    records, labels = [], []
    with path.open(encoding="utf-8", newline="") as source:
        for number, fields in enumerate(csv.reader(source, delimiter="\t"), 1):
            if len(fields) != 40 or fields[0] not in {"0", "1"}:
                raise ValueError(f"Criteo row {number} requires a binary label and 39 features")
            record = Record([float(value) if value else 0 for value in fields[1:14]], fields[14:])
            record.validate()
            records.append(record)
            labels.append(int(fields[0]))
    if not records:
        raise ValueError("The Criteo prefix is empty")
    return records, np.asarray(labels, dtype=np.int64)


def row_embeddings(
    predictor: Predictor, records: list[Record], chunk_size: int = 1024
) -> np.ndarray:
    if not isinstance(predictor.model, MLPCTR) or predictor.target != "ctr":
        raise ValueError("The retrieval proxy requires a trained MLP CTR checkpoint")
    if chunk_size < 1 or not records:
        raise ValueError("Embedding input and chunk size must be nonempty/positive")
    hidden = predictor.model.network[:-1]
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(records), chunk_size):
            dense, categorical = predictor.preprocessor.transform(
                records[offset : offset + chunk_size]
            )
            numeric = torch.from_numpy(dense).to(predictor.device)
            categories = torch.from_numpy(categorical).to(predictor.device)
            inputs = torch.cat([numeric, *predictor.model.embeddings(categories)], dim=1)
            vectors.append(hidden(inputs).cpu().numpy())
    result = np.concatenate(vectors)
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    if not np.isfinite(result).all() or (lengths == 0).any():
        raise ValueError("The MLP produced a nonfinite or zero retrieval representation")
    return np.ascontiguousarray(result / lengths, dtype=np.float32)


def proxy_queries(vectors: np.ndarray, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if count < 1:
        raise ValueError("At least one proxy query is required")
    random = np.random.default_rng(seed)
    anchors = random.integers(0, len(vectors), count)
    queries = vectors[anchors] + 0.2 * random.standard_normal(
        (count, vectors.shape[1]), dtype=np.float32
    )
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return np.ascontiguousarray(queries), anchors


def rank_real_candidates(
    predictor: Predictor, records: list[Record], ids: list[int], seed: int
) -> tuple[dict, list]:
    if predictor.target != "ctr" or not ids or len(set(ids)) != len(ids):
        raise ValueError("Ranking needs a CTR model and unique candidate row indices")
    if min(ids) < 0 or max(ids) >= len(records):
        raise ValueError("A candidate index is outside the real feature catalog")
    random = np.random.default_rng(seed)
    ads = [
        Ad(
            ad_id=f"proxy-ad-{index:06d}",
            bid_usd=float(random.uniform(0.5, 3)),
            quality=float(random.uniform(0.5, 1)),
            countries=("US",) if random.random() < 0.9 else ("GB",),
            active=bool(random.random() < 0.98),
            user_impressions=int(random.integers(0, 7)),
        )
        for index in ids
    ]
    ctr = predictor.predict([records[index] for index in ids])
    cvr = random.uniform(0.01, 0.15, len(ids))
    ranked = rank_candidates(ads, ctr, cvr, conversion_value_usd=50)
    report = {
        "candidate_count": len(ids),
        "candidate_source_rows": {ad.ad_id: index + 1 for ad, index in zip(ads, ids, strict=True)},
        "prediction_source": {
            "ctr": "real Criteo-trained logistic checkpoint on the retrieved real feature rows",
            "cvr": "seeded U(0.01, 0.15) illustration, not a trained or observed conversion model",
            "commercial_fields": "seeded simulation, not Criteo observations",
            "cvr_affects_cpc_order": False,
        },
        "cvr_definition": "Illustrative P(conversion | click, context)",
        "ranking_objective": "1000 * predicted CTR * simulated CPC bid",
        "candidates": [candidate.to_dict() for candidate in ranked],
    }
    return report, ranked


def replay_clicks(
    labels: np.ndarray, start_row: int, folder: Path, *, chunk_size: int = 1000
) -> dict:
    if not len(labels) or not np.isin(labels, [0, 1]).all() or chunk_size < 1 or start_row < 1:
        raise ValueError("Feedback requires binary labels, a source row and positive chunk size")
    folder.mkdir(parents=True, exist_ok=False)
    now = datetime.now(UTC)
    events = []
    for offset, label in enumerate(labels):
        row = start_row + offset
        timestamp = (now - timedelta(milliseconds=len(labels) - offset)).isoformat()
        for kind in ("impression", "click") if label else ("impression",):
            events.append(
                Event(
                    event_id=f"criteo-row-{row}:{kind}",
                    impression_id=f"criteo-row-{row}",
                    event_type=kind,
                    user_id="proxy-query-000000",
                    ad_id=f"proxy-ad-{row - 1:06d}",
                    event_time=timestamp,
                )
            )
    database = folder / "feedback.db"
    first_id = f"proxy-ad-{start_row - 1:06d}"
    with FeedbackStore(database) as store:
        cold = store.features("proxy-query-000000", first_id)
        inserted = store.append(list(reversed(events)) + [events[0], events[-1]])
        before_consume = store.features("proxy-query-000000", first_id)
        batches = []
        while True:
            batch = store.consume(limit=chunk_size)
            batches.append(batch)
            if batch["backlog"] == 0:
                break
        duplicate_append = store.append(events)
        replay_applied = 0
        while True:
            replay = store.consume(limit=chunk_size, consumer="replay-audit")
            replay_applied += replay["applied"]
            if replay["backlog"] == 0:
                break
        totals = dict(
            store.connection.execute(
                "SELECT SUM(impressions) AS impressions, SUM(clicks) AS clicks, "
                "SUM(conversions) AS conversions, COUNT(*) AS feature_keys FROM online_features"
            ).fetchone()
        )
        examples = [
            store.features("proxy-query-000000", f"proxy-ad-{start_row + index - 1:06d}")
            for index in range(min(3, len(labels)))
        ]
    expected = {"impressions": len(labels), "clicks": int(labels.sum()), "conversions": 0}
    if any(totals[key] != value for key, value in expected.items()):
        raise AssertionError("Materialized feedback counts do not match the observed labels")
    if duplicate_append or replay_applied:
        raise AssertionError("Replaying identical events changed the online feature counts")
    result = {
        **phase_metadata(),
        "source_rows_1_based": [start_row, start_row + len(labels) - 1],
        "backend": "local SQLite durable stream and materializer",
        "event_count": len(events),
        "appended_unique_events": inserted,
        "injected_duplicate_envelopes": 2,
        "duplicate_append_insertions": duplicate_append,
        "second_consumer_new_applications": replay_applied,
        "delivery_order": "reversed to exercise click-before-impression reconciliation",
        "cold_start": cold,
        "after_append_before_consume": before_consume,
        "consumer_batches": batches,
        "totals": totals,
        "sample_features": examples,
        "sample_events": [asdict(event) for event in events[:4]],
        "observed_click_rate": float(labels.mean()),
        "identity_boundary": (
            "One proxy ad per source row and one synthetic query identity. These labels "
            "are historical row outcomes, not outcomes caused by this lab's auction winner."
        ),
        "time_boundary": "Event times are generated replay times; no historical timestamps known",
        "model_update": (
            "None. Online counters are not wired into or used to retrain the CTR model."
        ),
    }
    write_json(folder / "analysis.json", result)
    return result


def prepare(
    data_dir: Path,
    training_dir: Path,
    output: Path,
    *,
    users: int = 10000,
    queries: int = 10000,
    k: int = 100,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    resolve_device(device)
    training = verify_training(data_dir, training_dir)
    records, labels = read_records(data_dir / "train.txt")
    if len(records) != training["configuration"]["rows"]:
        raise ValueError("The feature row count differs from the training recording")
    split = training["split"]["train_rows"]
    if len(records) - split < 64:
        raise ValueError("This replay requires at least 64 held-out records")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    runs = {run["model"]: run for run in training["runs"]}
    mlp = Predictor(training_dir / runs["mlp"]["checkpoint"], device)
    started = time.perf_counter()
    vectors = row_embeddings(mlp, records)
    embedding_seconds = time.perf_counter() - started
    query_vectors, anchors = proxy_queries(vectors, users, seed)
    source_description = (
        "L2-normalized 64-D MLP hidden activations of real Criteo feature rows; "
        "query proxies add seeded N(0,0.2) noise. Not an ad/user two-tower or relevance model."
    )
    retrieval = {}
    for name, kind, ef in (
        ("flat", "flat", 128),
        ("hnsw-128", "hnsw", 128),
        ("hnsw-256", "hnsw", 256),
    ):
        print(f"Lab 2: {name}, {len(records):,} real-feature candidates", flush=True)
        retrieval[name] = benchmark_retrieval(
            ads=len(records),
            users=users,
            dimensions=64,
            k=k,
            queries=queries,
            index_kind=kind,
            ef_search=ef,
            seed=seed,
            vectors=(vectors, query_vectors),
            embedding_source=source_description,
            output_dir=output / "lab2" / name,
        )
    l2 = {
        **phase_metadata(),
        "embedding_checkpoint_sha256": runs["mlp"]["checkpoint_sha256"],
        "embedding_seconds": embedding_seconds,
        "embedding_device": device,
        "search_device": "cpu",
        "first_query_anchor_source_row_1_based": int(anchors[0]) + 1,
        "queries_are_simulated": True,
        "ranking_input_index": "hnsw-256",
        "runs": retrieval,
    }
    write_json(output / "lab2" / "analysis.json", l2)
    logistic = Predictor(training_dir / runs["logistic"]["checkpoint"], device)
    ids = retrieval["hnsw-256"]["first_user_candidates"]
    ranking, ranked = rank_real_candidates(logistic, records, ids, seed)
    ranking.update(phase_metadata())
    ranking["ctr_checkpoint_sha256"] = runs["logistic"]["checkpoint_sha256"]
    ranking["inference_device"] = device
    ranking["retrieval_candidate_indices_0_based"] = ids
    write_json(output / "lab3" / "analysis.json", ranking)
    cases = {
        "first-price": run_auction(ranked, rule="first-price"),
        "second-price": run_auction(ranked),
        "no-quality": run_auction(ranked, quality_exponent=0),
        "no-fill": run_auction(ranked, floor_cpm_usd=1_000_000),
    }
    eligible = [
        row
        for row in ranked
        if not ineligibility_reasons(row.ad, "US") and row.expected_cpm_usd >= 0.5
    ]
    eligible.sort(key=lambda row: (-row.expected_cpm_usd * row.ad.quality, row.ad.ad_id))
    if len(eligible) < 2:
        raise ValueError("The recorded auction example requires at least two eligible candidates")
    winner, runner = eligible[:2]
    auction = {
        **phase_metadata(),
        "cases": cases,
        "rejection_reason_counts": dict(
            Counter(
                reason
                for reasons in cases["second-price"]["rejected"].values()
                for reason in reasons
            )
        ),
        "worked_price": {
            "winner": winner.to_dict(),
            "runner_up": runner.to_dict(),
            "runner_quality_adjusted_score": runner.expected_cpm_usd * runner.ad.quality,
            "runner_score_divided_by_winner_quality": (
                runner.expected_cpm_usd * runner.ad.quality / winner.ad.quality
            ),
        },
    }
    write_json(output / "lab4" / "analysis.json", auction)
    feedback = replay_clicks(labels[split:], split + 1, output / "lab6")
    payload = {"records": [asdict(record) for record in records[split : split + 64]]}
    write_json(output / "local-request-records.json", payload)
    result = {
        **phase_metadata(),
        "data_sha256": training["source"]["sample_sha256"],
        "training_analysis_sha256": file_sha256(training_dir / "analysis.json"),
        "training_directory": str(training_dir),
        "ctr_checkpoint": runs["logistic"]["checkpoint"],
        "ctr_checkpoint_sha256": runs["logistic"]["checkpoint_sha256"],
        "embedding_checkpoint_sha256": runs["mlp"]["checkpoint_sha256"],
        "source_rows": len(records),
        "request_source_rows_1_based": [split + 1, split + 64],
        "local_request_file_sha256": file_sha256(output / "local-request-records.json"),
        "feedback_impressions": feedback["totals"]["impressions"],
        "feedback_clicks": feedback["totals"]["clicks"],
        "azure_resource_operations": False,
    }
    write_json(output / "lineage.json", result)
    return result


def serving_inputs(output: Path, training_dir: Path) -> tuple[Path, list[Record]]:
    lineage = read_json(output / "lineage.json")
    checkpoint = training_dir / lineage["ctr_checkpoint"]
    if file_sha256(checkpoint) != lineage["ctr_checkpoint_sha256"]:
        raise ValueError("The serving checkpoint changed since candidate ranking")
    payload_path = output / "local-request-records.json"
    if file_sha256(payload_path) != lineage["local_request_file_sha256"]:
        raise ValueError("The real-record request fixture changed")
    records = [Record(**row) for row in read_json(payload_path)["records"]]
    if len(records) != 64:
        raise ValueError("The recorded serving fixture requires 64 real rows")
    for record in records:
        record.validate()
    return checkpoint, records


def run_workers(
    checkpoint: Path,
    records: list[Record],
    folder: Path,
    *,
    device: str,
    base_port: int,
    **settings,
) -> dict:
    from adtech_lab.distributed import distributed_experiment

    folder.mkdir(parents=True, exist_ok=False)
    report = distributed_experiment(
        str(checkpoint),
        str(folder),
        device=device,
        base_port=base_port,
        records=records,
        batch_size=len(records),
        **settings,
    )
    expected = Predictor(checkpoint, device).predict(records)
    for response in report["response_samples"].values():
        np.testing.assert_allclose(response["probabilities"], expected, rtol=1e-6, atol=1e-7)
    if not report["response_samples"]:
        raise AssertionError("The experiment returned no valid sample prediction")
    report["checkpoint_sha256"] = file_sha256(checkpoint)
    report["response_sample_parity_verified"] = True
    write_json(folder / "distributed.json", report)
    return report


def serve(
    output: Path, training_dir: Path, *, device: str, base_port: int, onnx_provider: str = "cpu"
) -> dict:
    import onnxruntime as ort

    from adtech_lab.exporting import export_checkpoint

    resolve_device(device)
    if onnx_provider not in {"cpu", "cuda"}:
        raise ValueError("ONNX provider must be cpu or cuda")
    provider = "CUDAExecutionProvider" if onnx_provider == "cuda" else "CPUExecutionProvider"
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} is unavailable; install the matching export extra")
    if onnx_provider == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    checkpoint, records = serving_inputs(output, training_dir)
    folder = output / "lab5"
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    predictor = Predictor(checkpoint, device)
    exported = export_checkpoint(str(checkpoint), str(folder / "models"), records=records)
    dense, categories = predictor.preprocessor.transform(records)
    torch_results = benchmark_model(
        ProbabilityModel(predictor.model),
        dense,
        categories,
        predictor.device,
        list(BATCHES),
        iterations=1000,
        warmup=100,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        exported["onnx_path"], sess_options=options, providers=[provider]
    )
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"Requested ONNX provider {provider} was not initialized")
    onnx_results = []
    for batch in BATCHES:
        inputs = {"dense": dense[:batch], "categorical": categories[:batch]}
        actual = session.run(["probabilities"], inputs)[0].reshape(-1)
        expected = predictor.predict(records[:batch])
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        for _ in range(100):
            session.run(["probabilities"], inputs)
        seconds = []
        started = time.perf_counter()
        for _ in range(1000):
            before = time.perf_counter()
            session.run(["probabilities"], inputs)
            seconds.append(time.perf_counter() - before)
        elapsed = time.perf_counter() - started
        onnx_results.append(
            {
                "batch_size": batch,
                **latency_summary(seconds),
                "batches_per_second": 1000 / elapsed,
                "examples_per_second": 1000 * batch / elapsed,
                "max_absolute_error": float(np.max(np.abs(actual - expected))),
            }
        )
    profile_options = ort.SessionOptions()
    profile_options.intra_op_num_threads = 1
    profile_options.inter_op_num_threads = 1
    profile_options.enable_profiling = True
    profile_options.profile_file_prefix = str(folder / "onnx-provider-profile")
    audit_session = ort.InferenceSession(
        exported["onnx_path"], sess_options=profile_options, providers=[provider]
    )
    audit_session.disable_fallback()
    if audit_session.get_providers()[0] != provider:
        raise RuntimeError(f"Requested ONNX audit provider {provider} was not initialized")
    audit_session.run(["probabilities"], {"dense": dense[:1], "categorical": categories[:1]})
    profile_path = audit_session.end_profiling()
    provider_events = Counter(
        event["args"]["provider"]
        for event in json.loads(Path(profile_path).read_text(encoding="utf-8"))
        if event.get("args", {}).get("provider")
    )
    if not provider_events.get(provider):
        raise RuntimeError(f"No executed ONNX nodes were recorded for {provider}")
    del session, audit_session
    http = {}
    for batch in BATCHES:
        print(f"Lab 5: {device} HTTP batch {batch}", flush=True)
        http[str(batch)] = run_workers(
            checkpoint,
            records[:batch],
            folder / f"batch-{batch}",
            device=device,
            base_port=base_port,
            workers=1,
            duration=10,
            rate=40,
        )
    result = {
        **phase_metadata(),
        "device": device,
        "checkpoint_sha256": file_sha256(checkpoint),
        "torch_probability_forward": torch_results,
        f"onnxruntime_{onnx_provider}": onnx_results,
        "onnxruntime_provider": provider,
        "onnxruntime_version": ort.__version__,
        "onnxruntime_executed_provider_events": dict(provider_events),
        "onnxruntime_profile": profile_path,
        "export": exported,
        "http": http,
        "boundary": (
            "Resident preprocessed probability-forward timing excludes parsing, queues and "
            "network. HTTP includes them. Fixed real-record payloads are reused, not a "
            "random traffic trace. ONNX session.run includes host/device copies for CUDA; "
            "it is not equivalent to the resident-tensor PyTorch timing."
        ),
        "gpu_status": (
            "NOT RUN" if device == onnx_provider == "cpu"
            else f"PyTorch {device}; ONNX {onnx_provider}; FAISS CPU"
        ),
    }
    write_json(folder / "analysis.json", result)
    return result


def distribute(output: Path, training_dir: Path, *, device: str, base_port: int) -> dict:
    resolve_device(device)
    checkpoint, records = serving_inputs(output, training_dir)
    folder = output / "lab7"
    folder.mkdir(parents=True, exist_ok=False)
    scenarios = [
        ("one-healthy", {"workers": 1, "rate": 80}),
        ("two-healthy", {"workers": 2, "rate": 80}),
        ("one-overloaded", {"workers": 1, "rate": 600}),
        ("two-overloaded", {"workers": 2, "rate": 600}),
        (
            "slow-round-robin",
            {
                "slow_worker_ms": 200,
                "policy": "round-robin",
                "circuit_failures": 0,
            },
        ),
        (
            "slow-least-loaded",
            {
                "slow_worker_ms": 200,
                "policy": "least-loaded",
                "circuit_failures": 0,
            },
        ),
        (
            "killed-no-breaker",
            {
                "kill_worker_after": 6,
                "policy": "round-robin",
                "circuit_failures": 0,
            },
        ),
        (
            "killed-breaker",
            {
                "kill_worker_after": 6,
                "policy": "round-robin",
                "circuit_failures": 3,
            },
        ),
    ]
    results = {}
    for name, overrides in scenarios:
        print(f"Lab 7: {name}", flush=True)
        settings = {"workers": 2, "rate": 80, "duration": 15}
        settings.update(overrides)
        results[name] = run_workers(
            checkpoint,
            records[:1],
            folder / name,
            device=device,
            base_port=base_port,
            **settings,
        )
    result = {
        **phase_metadata(),
        "device": device,
        "checkpoint_sha256": file_sha256(checkpoint),
        "scenarios": results,
        "slo_target_fraction": 0.99,
        "slo_ms": 100,
        "boundary": (
            "One 15-second trial per scenario, fixed batch-1 real record, same-host processes. "
            "These are not maximum-capacity measurements, multi-node tests, or a statistical "
            "routing comparison. Least-loaded uses client-observed inflight counts."
        ),
    }
    write_json(folder / "analysis.json", result)
    return result


def design(output: Path) -> dict:
    feedback = read_json(output / "lab6" / "analysis.json")
    distributed = read_json(output / "lab7" / "analysis.json")
    one = distributed["scenarios"]["one-healthy"]
    measured = one["slo_goodput_requests_per_second"]
    if measured <= 0:
        raise ValueError("A positive observed one-worker goodput is required for the exercise")
    target, fraction, reserve = 1000, 0.7, 1
    active = math.ceil(target / (measured * fraction))
    hourly = (active + reserve) * 0.1 + 5
    impressions_per_second = 1000
    events_per_second = impressions_per_second * (1 + feedback["observed_click_rate"])
    result = {
        **phase_metadata(),
        "execution": "LOCAL ARITHMETIC ONLY; no Azure login, API call or resource creation",
        "observed_one_worker": {
            "device": distributed["device"],
            "slo_goodput_requests_per_second": measured,
            "offered_rate": one["arrival_rate_requests_per_second"],
            "fraction_offered_within_100ms": one["fraction_offered_successful_within_slo"],
            "met_99_percent_target": one["fraction_offered_successful_within_slo"] >= 0.99,
            "request_unit": "one HTTP request containing one candidate row",
        },
        "replica_arithmetic_exercise": {
            "target_requests_per_second": target,
            "usable_fraction": fraction,
            "reserved_replicas": reserve,
            "active_replicas": active,
            "provisioned_replicas": active + reserve,
            "assumed_worker_hourly_usd": 0.1,
            "assumed_other_hourly_usd": 5,
            "hourly_total_usd": hourly,
            "usd_per_million_successful_requests": hourly * 1_000_000 / (target * 3600),
            "not_a_recommendation": (
                "Short-run achieved goodput is not a measured saturation ceiling. Replica "
                "independence, linear scaling, the target success rate and these prices "
                "are assumptions, not Azure measurements."
            ),
        },
        "hypothetical_gpu_calculator": estimate_capacity(10000, 2000, 0.7, 1, 3, 5, 10000),
        "gpu_input_status": (
            "2000 req/s/GPU and all GPU prices are assumed, not this "
            f"{distributed['device'].upper()} run"
        ),
        "stream_arithmetic": {
            "assumed_impressions_per_second": impressions_per_second,
            "observed_sample_click_rate": feedback["observed_click_rate"],
            "assumed_bytes_per_event": 1024,
            "events_per_second": events_per_second,
            "decimal_gb_per_day": events_per_second * 1024 * 86400 / 1e9,
            "sampling_warning": (
                "The Criteo class mix is sampled, not a live traffic CTR forecast. "
                "No conversions, replication, retries or envelope overhead included."
            ),
        },
        "azure_mapping": {
            "compute": "AKS CPU/GPU pools require separate target-cloud validation",
            "network": "VNet, private endpoints and ingress; tenant/network design not applied",
            "storage": "Blob/ADLS for records and artifacts; registry for model versions",
            "events": "Event Hubs or managed Kafka as a later replacement for local SQLite",
            "online_features": "A low-latency feature store with explicit freshness and TTL",
            "inference": "PyTorch initially; validate TensorRT/Triton on target hardware later",
            "monitoring": "Azure Monitor/OpenTelemetry: p99, timely goodput, queues, drift, cost",
            "training": "Azure ML or scheduled GPU jobs; train-only transforms and model registry",
        },
    }
    write_json(output / "lab8" / "analysis.json", result)
    return result


def summarize(output: Path, training_dir: Path) -> dict:
    phases = {
        str(number): read_json(output / f"lab{number}" / "analysis.json") for number in range(2, 9)
    }
    lineage = read_json(output / "lineage.json")
    training = read_json(training_dir / "analysis.json")
    if file_sha256(training_dir / "analysis.json") != lineage["training_analysis_sha256"]:
        raise ValueError("The training recording changed during the connected lab run")
    result = {
        "title": "Real Criteo + explicit simulation: eight local ad-platform labs",
        "scope": SCOPE,
        "lineage": lineage,
        "lab1": training,
        "lab2": phases["2"],
        "lab3": phases["3"],
        "lab4": phases["4"],
        "lab5": phases["5"],
        "lab6": phases["6"],
        "lab7": phases["7"],
        "lab8": phases["8"],
        "phase_sha256": {
            number: file_sha256(output / f"lab{number}" / "analysis.json") for number in phases
        },
    }
    write_json(output / "analysis.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("prepare", "serve", "distribute", "design", "all"), default="all"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--onnx-provider", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--base-port", type=int, default=18380)
    args = parser.parse_args()
    verify_training(args.data, args.training)
    resolve_device(args.device)
    if args.stage in {"prepare", "all"}:
        prepare(args.data, args.training, args.output, device=args.device)
    if args.stage in {"serve", "all"}:
        serve(
            args.output, args.training, device=args.device, base_port=args.base_port,
            onnx_provider=args.onnx_provider,
        )
    if args.stage in {"distribute", "all"}:
        distribute(args.output, args.training, device=args.device, base_port=args.base_port)
    if args.stage in {"design", "all"}:
        design(args.output)
        summarize(args.output, args.training)
    print(json.dumps({"stage": args.stage, "output": str(args.output), "azure_operations": False}))


if __name__ == "__main__":
    main()
