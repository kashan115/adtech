"""Replay the saved CPU ranking experiment and preserve its teaching evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from adtech_lab.auction import RankedAd, ineligibility_reasons
from adtech_lab.common import binary_metrics, environment, latency_summary, read_json, write_json
from adtech_lab.data import synthetic_dataset, synthetic_records
from adtech_lab.models import Predictor
from adtech_lab.ranking import rank_candidates, ranking_demo

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
FEATURE_SEED = 314159
CONVERSION_VALUE_USD = 50.0
ITERATIONS = 500
WARMUP = 20


def probabilities(model: Predictor, tensors: tuple[torch.Tensor, ...]) -> np.ndarray:
    with torch.inference_mode():
        return torch.sigmoid(model.model(*tensors)).cpu().numpy().reshape(-1)


def benchmark(operation: Callable[[], list[RankedAd]], boundary: str) -> dict:
    for _ in range(WARMUP):
        operation()
    seconds = []
    started = time.perf_counter()
    for _ in range(ITERATIONS):
        before = time.perf_counter()
        result = operation()
        seconds.append(time.perf_counter() - before)
    elapsed = time.perf_counter() - started
    if len(result) != 100:
        raise ValueError("Each measured request must rank all 100 candidates")
    return {
        "boundary": boundary,
        "candidates_per_request": 100,
        "warmup_requests": WARMUP,
        **latency_summary(seconds),
        "rank_requests_per_second": ITERATIONS / elapsed,
        "candidate_pairs_per_second": 100 * ITERATIONS / elapsed,
        "elapsed_seconds": elapsed,
        "raw_seconds": seconds,
    }


def main() -> None:
    torch.set_num_threads(4)
    retrieval_path = PROJECT / "artifacts" / "lab2-cpu-office-20261009" / "analysis.json"
    ctr_path = PROJECT / "artifacts" / "lab1-cpu-office-20261009" / "first" / "ctr_logistic_cpu.pt"
    cvr_path = ROOT / "cvr" / "cvr_logistic_cpu.pt"
    ranking_path = ROOT / "ranking.json"
    retrieval, saved = read_json(retrieval_path), read_json(ranking_path)
    ids = retrieval["first_user_candidates"]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("The Lab 2 handoff must contain exactly 100 unique candidate IDs")
    replay = ranking_demo(100, FEATURE_SEED, str(ctr_path), str(cvr_path), ids)
    # JSON stores Ad.countries tuples as arrays.
    if json.loads(json.dumps(replay, allow_nan=False)) != saved:
        raise ValueError("Saved ranking differs from a complete CLI-equivalent replay")

    ctr, cvr = Predictor(ctr_path), Predictor(cvr_path)
    if (ctr.target, cvr.target) != ("ctr", "cvr"):
        raise ValueError("This experiment requires separate CTR and conditional-CVR targets")
    records = synthetic_records(100, FEATURE_SEED)
    by_id = {row["ad"]["ad_id"]: RankedAd.from_dict(row) for row in saved["candidates"]}
    expected_ids = [f"ad-{ad_id:06d}" for ad_id in ids]
    if set(by_id) != set(expected_ids):
        raise ValueError("Ranking must preserve the Lab 2 candidate set")
    ads = [by_id[ad_id].ad for ad_id in expected_ids]
    p_ctr, p_cvr = ctr.predict(records), cvr.predict(records)
    for field, values in (("p_ctr", p_ctr), ("p_cvr_given_click", p_cvr)):
        np.testing.assert_array_equal(
            values, np.array([getattr(by_id[ad_id], field) for ad_id in expected_ids])
        )
    ctr_dense, ctr_categories = ctr.preprocessor.transform(records)
    cvr_dense, cvr_categories = cvr.preprocessor.transform(records)
    ctr_tensors = tuple(torch.from_numpy(x) for x in (ctr_dense, ctr_categories))
    cvr_tensors = tuple(torch.from_numpy(x) for x in (cvr_dense, cvr_categories))
    np.testing.assert_array_equal(p_ctr, probabilities(ctr, ctr_tensors))
    np.testing.assert_array_equal(p_cvr, probabilities(cvr, cvr_tensors))
    np.testing.assert_array_equal(ctr_categories, cvr_categories)
    if np.array_equal(ctr_dense, cvr_dense):
        raise ValueError("The independently fitted dense preprocessors should differ")

    retrieved_rows = retrieval["sample_output"]["candidates"]
    if [row["ad_row"] for row in retrieved_rows] != ids:
        raise ValueError("Retrieval similarities and the candidate ID handoff disagree")
    rows = []
    for position, (ad, vector_result) in enumerate(zip(ads, retrieved_rows, strict=True), 1):
        item = by_id[ad.ad_id]
        np.testing.assert_allclose(
            item.expected_cpm_usd, 1000 * item.p_ctr * ad.bid_usd, rtol=1e-12
        )
        np.testing.assert_allclose(
            item.advertiser_value_per_impression_usd,
            item.p_ctr * item.p_cvr_given_click * CONVERSION_VALUE_USD,
            rtol=1e-6,
        )
        rows.append(
            {
                "ad_id": ad.ad_id,
                "retrieval_position": position,
                "retrieval_similarity": vector_result["cosine_similarity"],
                "p_ctr": item.p_ctr,
                "p_cvr_given_click": item.p_cvr_given_click,
                "p_conversion_per_impression": item.p_ctr * item.p_cvr_given_click,
                "billing": ad.billing,
                "bid_usd": ad.bid_usd,
                "expected_cpm_usd": item.expected_cpm_usd,
                "advertiser_value_per_impression_usd": item.advertiser_value_per_impression_usd,
                "ineligibility_reasons_US": ineligibility_reasons(ad, "US"),
            }
        )
    objectives = {
        "retrieval": "retrieval_similarity",
        "ctr": "p_ctr",
        "seller": "expected_cpm_usd",
        "advertiser": "advertiser_value_per_impression_usd",
    }
    orders = {}
    for objective, field in objectives.items():
        ordered = sorted(rows, key=lambda row: (-row[field], row["ad_id"]))
        orders[objective] = [row["ad_id"] for row in ordered]
        for position, row in enumerate(ordered, 1):
            row[f"rank_{objective}"] = position
    if orders["retrieval"] != expected_ids:
        raise ValueError("The saved retrieval order should match descending similarities")
    if orders["seller"] != [row["ad"]["ad_id"] for row in saved["candidates"]]:
        raise ValueError("Expected-value order differs from the CLI ranking")

    sample = rows[0]
    doubled_ads = [replace(ads[0], bid_usd=ads[0].bid_usd * 2), *ads[1:]]
    doubled_bid = rank_candidates(doubled_ads, p_ctr, p_cvr, CONVERSION_VALUE_USD)
    doubled_cvr = p_cvr.copy()
    doubled_cvr[0] = min(float(p_cvr[0]) * 2, 1.0)
    cvr_change = rank_candidates(ads, p_ctr, doubled_cvr, CONVERSION_VALUE_USD)
    if [row.ad.ad_id for row in cvr_change] != orders["seller"]:
        raise ValueError("Conditional CVR must not change CPC seller-revenue ordering")
    experiments = {}
    for name, output in (
        ("double_first_bid", doubled_bid),
        ("double_first_cvr_capped", cvr_change),
    ):
        index = next(i for i, row in enumerate(output) if row.ad.ad_id == ads[0].ad_id)
        experiments[name] = {"rank_seller": index + 1, **output[index].to_dict()}

    model_summaries = {}
    for target, path, predictor in (("ctr", ctr_path, ctr), ("cvr", cvr_path, cvr)):
        training = read_json(path.parent / "comparison.json")
        run = next(row for row in training["runs"] if row["model"] == "logistic")
        model_summaries[target] = {
            "checkpoint": str(path.relative_to(PROJECT)),
            "target": predictor.target,
            "data_source": predictor.metadata["data_source"],
            "training_seed": predictor.metadata["seed"],
            **training["split"],
            "epochs": len(run["epoch_log_losses"]),
            "parameters": run["parameters"],
            "parameter_bytes": run["parameter_bytes"],
            "checkpoint_bytes": path.stat().st_size,
            "training_seconds": run["training_seconds"],
            "holdout": run["holdout"],
        }
    cvr_data = synthetic_dataset(20000, cvr.preprocessor.buckets, 43, "cvr")
    split = model_summaries["cvr"]["train_rows"]
    held_tensors = (
        torch.from_numpy(cvr.preprocessor.normalize(cvr_data.dense[split:])),
        torch.from_numpy(cvr_data.categorical[split:]),
    )
    held_probabilities = probabilities(cvr, held_tensors)
    held_labels = cvr_data.labels[split:]
    held_metrics = binary_metrics(held_labels, held_probabilities)
    for metric in ("log_loss", "roc_auc", "brier_score", "ece_10_bins"):
        np.testing.assert_allclose(
            held_metrics[metric], model_summaries["cvr"]["holdout"][metric], rtol=1e-5, atol=1e-7
        )
    train_rate = float(cvr_data.labels[:split].mean())
    cvr_audit = {
        "train_positives": int(cvr_data.labels[:split].sum()),
        "holdout_positives": int(held_labels.sum()),
        "train_positive_rate": train_rate,
        "holdout_mean_prediction": float(held_probabilities.mean()),
        "reloaded_holdout": held_metrics,
        "constant_train_rate_baseline": binary_metrics(
            held_labels, np.full(len(held_labels), train_rate)
        ),
    }

    def score_raw() -> list[RankedAd]:
        return rank_candidates(
            ads, ctr.predict(records), cvr.predict(records), CONVERSION_VALUE_USD
        )

    def score_encoded() -> list[RankedAd]:
        return rank_candidates(
            ads,
            probabilities(ctr, ctr_tensors),
            probabilities(cvr, cvr_tensors),
            CONVERSION_VALUE_USD,
        )

    if score_raw() != score_encoded():
        raise ValueError("The raw-feature and pre-encoded paths must return the same ranking")
    timings = {
        "raw_features": benchmark(
            score_raw, "both checkpoint preprocessors, two model predictions, value math and sort"
        ),
        "pre_encoded": benchmark(
            score_encoded, "resident encoded tensors, two model predictions, value math and sort"
        ),
    }
    request = {
        "user_id": "user-000000",
        "candidate_count": 100,
        "feature_seed": FEATURE_SEED,
        "feature_source": "synthetic per-candidate records, independent of Lab 2 embeddings",
        "conversion_value_usd": CONVERSION_VALUE_USD,
        "ctr_checkpoint": str(ctr_path.relative_to(PROJECT)),
        "cvr_checkpoint": str(cvr_path.relative_to(PROJECT)),
        "candidates": [
            {
                "retrieval_position": index,
                "ad": asdict(ad),
                "features": asdict(record),
            }
            for index, (ad, record) in enumerate(zip(ads, records, strict=True), 1)
        ],
    }
    sample_input = {key: value for key, value in request.items() if key != "candidates"}
    sample_input["candidate"] = request["candidates"][0]
    sample_input["note"] = "One complete record from the 100-candidate request, not a 100-row batch"
    sample_output = {
        "user_id": request["user_id"],
        "ranking_population": 100,
        "auction_run": False,
        **sample,
        "conversion_value_usd": CONVERSION_VALUE_USD,
    }
    preprocessing = {
        target: {
            "raw_dense_first_3": records[0].dense[:3],
            "train_mean_first_3": model.preprocessor.mean[:3],
            "train_scale_first_3": model.preprocessor.scale[:3],
            "standardized_dense_first_3": dense[0, :3].astype(float).tolist(),
            "category_buckets_first_3": categories[0, :3].tolist(),
        }
        for target, model, dense, categories in (
            ("ctr", ctr, ctr_dense, ctr_categories),
            ("cvr", cvr, cvr_dense, cvr_categories),
        )
    }
    sources = [
        Path(__file__).resolve(),
        *[
            PROJECT / "src" / "adtech_lab" / name
            for name in (
                "ranking.py",
                "models.py",
                "data.py",
                "auction.py",
                "common.py",
                "training.py",
            )
        ],
        retrieval_path,
        ranking_path,
        ctr_path,
        cvr_path,
    ]
    analysis = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": {**environment(), "torch": torch.__version__, "torch_threads": 4},
        "candidate_count": 100,
        "feature_seed": FEATURE_SEED,
        "conversion_value_usd": CONVERSION_VALUE_USD,
        "models": model_summaries,
        "cvr_audit": cvr_audit,
        "objectives": objectives,
        "orders": orders,
        "candidates_in_retrieval_order": rows,
        "eligible_for_US_before_floor": sum(not row["ineligibility_reasons_US"] for row in rows),
        "sample_input": sample_input,
        "sample_output": sample_output,
        "sample_preprocessing": preprocessing,
        "counterfactuals": experiments,
        "timings": timings,
        "timing_scope": (
            "500 serial replays of the same 100-candidate request per path, 20 warmups each. "
            "Excludes retrieval, feature generation/fetch, file or model loading, network, "
            "queueing and serialization. Two separate passes; not service capacity or an SLO."
        ),
        "checks": {
            "cli_replay_identical": True,
            "all_100_ids_preserved": True,
            "predictions_identical_after_reload": True,
            "value_equations_match": True,
            "float32_value_equation_relative_tolerance": 1e-6,
            "raw_and_encoded_rankings_identical": True,
            "cvr_holdout_metrics_reproduced": True,
            "cvr_does_not_change_cpc_seller_order": True,
        },
        "sha256": {
            str(path.relative_to(PROJECT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    write_json(ROOT / "ranking-input.json", request)
    write_json(ROOT / "sample-input.json", sample_input)
    write_json(ROOT / "sample-output.json", sample_output)
    write_json(ROOT / "analysis.json", analysis)
    np.savez_compressed(
        ROOT / "ranking-evidence.npz",
        candidate_ids=np.asarray(ids, dtype=np.int64),
        ctr_dense=ctr_dense,
        ctr_categories=ctr_categories,
        cvr_dense=cvr_dense,
        cvr_categories=cvr_categories,
        p_ctr=p_ctr,
        p_cvr_given_click=p_cvr,
        cvr_holdout_labels=held_labels,
        cvr_holdout_probabilities=held_probabilities,
        raw_feature_seconds=np.asarray(timings["raw_features"]["raw_seconds"]),
        pre_encoded_seconds=np.asarray(timings["pre_encoded"]["raw_seconds"]),
    )
    with (ROOT / "ranking.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["rank_seller"]):
            writer.writerow(
                {**row, "ineligibility_reasons_US": ";".join(row["ineligibility_reasons_US"])}
            )
    print(
        f"Ranked {len(ids)} candidates with two trained CPU models. "
        f"Top seller candidate: {orders['seller'][0]}; "
        f"top CTR: {orders['ctr'][0]}; top advertiser value: {orders['advertiser'][0]}."
    )
    print(f"Saved inputs, predictions, objective comparisons, timing evidence and CSV to {ROOT}")


if __name__ == "__main__":
    main()
