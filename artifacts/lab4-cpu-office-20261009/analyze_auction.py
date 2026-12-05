from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from adtech_lab.auction import Ad, RankedAd, ineligibility_reasons, run_auction
from adtech_lab.common import environment, latency_summary, read_json, write_json

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent.parent
SOURCE = ROOT / "artifacts" / "lab3-cpu-office-20261009" / "ranking.json"
BASE = {
    "country": "US",
    "rule": "second-price",
    "floor_cpm_usd": 1.0,
    "quality_exponent": 1.0,
    "score_increment": 0.0,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit(candidates: list[RankedAd], config: dict) -> tuple[list[dict], list[dict]]:
    rows = []
    for position, candidate in enumerate(candidates, 1):
        ad = candidate.ad
        reasons = ineligibility_reasons(ad, config["country"])
        if candidate.expected_cpm_usd < config["floor_cpm_usd"]:
            reasons.append("below_floor")
        factor = ad.quality ** config["quality_exponent"]
        rows.append(
            {
                "ad_id": ad.ad_id,
                "input_position": position,
                "billing": ad.billing,
                "bid_usd": ad.bid_usd,
                "p_ctr": candidate.p_ctr,
                "p_cvr_given_click": candidate.p_cvr_given_click,
                "expected_cpm_usd": candidate.expected_cpm_usd,
                "quality": ad.quality,
                "quality_factor": factor,
                "quality_adjusted_score": candidate.expected_cpm_usd * factor,
                "active": ad.active,
                "countries": list(ad.countries),
                "remaining_budget_usd": ad.remaining_budget_usd,
                "frequency_cap": ad.frequency_cap,
                "user_impressions": ad.user_impressions,
                "eligible": not reasons,
                "reasons": reasons,
                "auction_position": None,
            }
        )
    eligible = sorted(
        (row for row in rows if row["eligible"]),
        key=lambda row: (-row["quality_adjusted_score"], row["ad_id"]),
    )
    for position, row in enumerate(eligible, 1):
        row["auction_position"] = position
    return rows, eligible


def record_case(name: str, candidates: list[RankedAd], config: dict, input_spec: dict) -> dict:
    result = run_auction(candidates, **config)
    rows, eligible = audit(candidates, config)
    rejected = {row["ad_id"]: row["reasons"] for row in rows if not row["eligible"]}
    require(result["rejected"] == rejected, f"{name}: rejection reasons differ")
    require(result["eligible_count"] == len(eligible), f"{name}: eligible count differs")
    if eligible:
        winner = eligible[0]
        require(result["winner"] == winner["ad_id"], f"{name}: allocation differs")
        price = result["clearing_cpm_usd"]
        require(
            config["floor_cpm_usd"] <= price <= winner["expected_cpm_usd"],
            f"{name}: price is outside the eligible floor/bid interval",
        )
        require(
            result["price_per_impression_usd"] == price / 1000,
            f"{name}: per-impression unit conversion differs",
        )
    else:
        require(
            result["winner"] is None and result["clearing_cpm_usd"] is None,
            f"{name}: expected a genuine no-fill result",
        )
    return {
        "name": name,
        "input": input_spec,
        "candidate_count": len(candidates),
        "configuration": config,
        "result": result,
        "allocation_order": [row["ad_id"] for row in eligible],
        "runner_up": eligible[1] if len(eligible) > 1 else None,
    }


def toy_candidate(ad_id: str, cpm: float, quality: float = 1.0, **metadata) -> RankedAd:
    return RankedAd(
        Ad(ad_id, cpm, billing="cpm", quality=quality, **metadata),
        p_ctr=0.1,
        p_cvr_given_click=0.2,
        expected_cpm_usd=cpm,
        advertiser_value_per_impression_usd=1.0,
    )


def save_rows(filename: str, rows: list[dict]) -> None:
    with (RUN / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "countries": ";".join(row["countries"]),
                    "reasons": ";".join(row["reasons"]),
                }
            )


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    lab3 = read_json(SOURCE.with_name("analysis.json"))
    require(
        lab3["sha256"][str(SOURCE.relative_to(ROOT))] == source_hash,
        "Lab 3 ranking no longer matches its recorded evidence",
    )
    snapshot_path = RUN / "auction-input.json"
    if snapshot_path.exists():
        require(snapshot_path.read_bytes() == source_bytes, "Saved auction input has changed")
    else:
        snapshot_path.write_bytes(source_bytes)
    source = read_json(snapshot_path)
    candidates = [RankedAd.from_dict(value) for value in source["candidates"]]
    before = json.dumps([candidate.to_dict() for candidate in candidates], sort_keys=True)
    require(len(candidates) == 100, "This recorded workshop requires 100 Lab 3 candidates")
    require(len({candidate.ad.ad_id for candidate in candidates}) == 100, "IDs must be unique")
    input_spec = {"snapshot": snapshot_path.name}
    cases = {}
    for rule in ("first-price", "second-price"):
        config = {**BASE, "rule": rule}
        case = record_case(rule, candidates, config, input_spec)
        require(
            case["result"] == read_json(RUN / f"{rule}.json"),
            f"{rule}: replay does not match the saved CLI result",
        )
        cases[rule] = case
    first = cases["first-price"]["result"]
    second = cases["second-price"]["result"]
    rows, eligible = audit(candidates, BASE)
    require(len(eligible) == lab3["eligible_for_US_before_floor"], "Lab 3 handoff differs")
    winner, runner = eligible[:2]
    threshold = (runner["quality_adjusted_score"] + BASE["score_increment"]) / winner[
        "quality_factor"
    ]
    floored = max(BASE["floor_cpm_usd"], threshold)
    capped = min(winner["expected_cpm_usd"], floored)
    require(
        math.isclose(capped, second["clearing_cpm_usd"], rel_tol=1e-12),
        "Independent price trace differs from the auction",
    )
    require(first["winner"] == second["winner"], "Price rule unexpectedly changed allocation")
    trace = {
        "configuration": BASE,
        "lab3_rank_one": rows[0],
        "winner": winner,
        "runner_up": runner,
        "normalized_runner_threshold_cpm_usd": threshold,
        "after_floor_cpm_usd": floored,
        "after_bid_cap_cpm_usd": capped,
        "first_price_cpm_usd": first["clearing_cpm_usd"],
        "second_price_cpm_usd": second["clearing_cpm_usd"],
        "first_price_per_impression_usd": first["price_per_impression_usd"],
        "second_price_per_impression_usd": second["price_per_impression_usd"],
        "synthetic_price_difference_cpm_usd": first["clearing_cpm_usd"] - capped,
        "floor_binding": floored != threshold,
        "bid_cap_binding": capped != floored,
    }
    for exponent in (0, 2, 3):
        name = f"quality-{exponent}"
        config = {**BASE, "quality_exponent": exponent}
        cases[name] = record_case(name, candidates, config, input_spec)
    for floor in (500, 700, 900, 1000):
        name = f"floor-{floor}"
        cases[name] = record_case(name, candidates, {**BASE, "floor_cpm_usd": floor}, input_spec)
    cases["country-GB"] = record_case(
        "country-GB", candidates, {**BASE, "country": "GB"}, input_spec
    )
    winner_id = winner["ad_id"]
    for name, change in (
        ("inactive-winner", {"active": False}),
        ("exhausted-winner", {"remaining_budget_usd": 0.0}),
        ("capped-winner", {"user_impressions": winner["frequency_cap"]}),
        ("tiny-positive-budget", {"remaining_budget_usd": 0.000001}),
    ):
        changed = [
            replace(candidate, ad=replace(candidate.ad, **change))
            if candidate.ad.ad_id == winner_id
            else candidate
            for candidate in candidates
        ]
        spec = {**input_spec, "ad_overrides": {winner_id: change}}
        cases[name] = record_case(name, changed, BASE, spec)
    cases["all-inactive"] = record_case(
        "all-inactive",
        [replace(candidate, ad=replace(candidate.ad, active=False)) for candidate in candidates],
        BASE,
        {**input_spec, "all_ad_overrides": {"active": False}},
    )
    handcrafted = [
        ("winner-quality-divisor", [toy_candidate("a", 10, 0.8), toy_candidate("b", 12, 0.5)], {}),
        (
            "raw-floor-before-quality",
            [toy_candidate("below", 4, 10), toy_candidate("eligible", 6, 0.2)],
            {"floor_cpm_usd": 5.0},
        ),
        ("single-bidder", [toy_candidate("solo", 3, 0.8)], {"floor_cpm_usd": 2.0}),
        ("tie", [toy_candidate("z", 3), toy_candidate("a", 3)], {}),
        (
            "increment-cap",
            [toy_candidate("z", 3), toy_candidate("a", 3)],
            {"score_increment": 10.0},
        ),
        (
            "single-positive-increment",
            [toy_candidate("solo", 10, 0.5)],
            {"score_increment": 2.0},
        ),
        ("zero-floor-zero-bid", [toy_candidate("zero", 0)], {"floor_cpm_usd": 0.0}),
        ("positive-floor-zero-bid", [toy_candidate("zero", 0)], {}),
        ("empty", [], {}),
        (
            "all-five-reasons",
            [
                toy_candidate(
                    "blocked",
                    0,
                    active=False,
                    countries=("GB",),
                    remaining_budget_usd=0,
                    frequency_cap=2,
                    user_impressions=2,
                )
            ],
            {},
        ),
    ]
    for name, toy_ads, overrides in handcrafted:
        spec = {"handcrafted_candidates": [candidate.to_dict() for candidate in toy_ads]}
        cases[name] = record_case(name, toy_ads, {**BASE, **overrides}, spec)
    expected_toys = {
        "winner-quality-divisor": ("a", 7.5),
        "raw-floor-before-quality": ("eligible", 5),
        "single-bidder": ("solo", 2),
        "tie": ("a", 3),
        "increment-cap": ("a", 3),
        "single-positive-increment": ("solo", 4),
        "zero-floor-zero-bid": ("zero", 0),
        "positive-floor-zero-bid": (None, None),
        "empty": (None, None),
        "all-five-reasons": (None, None),
    }
    for name, expected in expected_toys.items():
        result = cases[name]["result"]
        require(
            (result["winner"], result["clearing_cpm_usd"]) == expected,
            f"{name}: fixed arithmetic expectation failed",
        )
    invalid_inputs = []
    for name, values, overrides in (
        ("duplicate-ids", [candidates[0], candidates[0]], {}),
        ("negative-floor", candidates, {"floor_cpm_usd": -1}),
        ("negative-exponent", candidates, {"quality_exponent": -1}),
        ("nonfinite-increment", candidates, {"score_increment": math.inf}),
        ("unsupported-rule", candidates, {"rule": "gsp"}),
    ):
        try:
            run_auction(values, **{**BASE, **overrides})
        except ValueError as error:
            invalid_inputs.append({"case": name, "error_type": "ValueError", "message": str(error)})
        else:
            raise ValueError(f"{name}: invalid input was accepted")
    warmup, repetitions = 100, 2000
    for _ in range(warmup):
        run_auction(candidates, **BASE)
    seconds = []
    for _ in range(repetitions):
        start = time.perf_counter()
        result = run_auction(candidates, **BASE)
        seconds.append(time.perf_counter() - start)
    require(result == second, "Repeated calls changed the auction result")
    require(
        json.dumps([candidate.to_dict() for candidate in candidates], sort_keys=True) == before,
        "The auction mutated its input snapshot",
    )
    require(SOURCE.read_bytes() == source_bytes, "The original Lab 3 report changed")
    counts = Counter(reason for row in rows for reason in row["reasons"])
    groups = Counter(" + ".join(row["reasons"]) or "eligible" for row in rows)
    timing = {
        **latency_summary(seconds),
        "warmup_requests": warmup,
        "candidates_per_request": len(candidates),
        "serial_auctions_per_second": len(seconds) / sum(seconds),
        "raw_seconds": seconds,
        "boundary": "resident RankedAd objects: eligibility, floor, quality, sort, price, result",
        "excluded": "JSON/file/model loading, predictions, feature fetch, network, queues, ledger",
        "traffic": "the same immutable 100-candidate snapshot, serial replay, not service capacity",
    }
    write_json(RUN / "price-trace.json", trace)
    write_json(RUN / "scenarios.json", {"cases": cases, "invalid_inputs": invalid_inputs})
    save_rows("eligibility.csv", rows)
    save_rows("eligible-order.csv", eligible)
    fingerprints = {}
    for path in (
        Path(__file__),
        SOURCE,
        snapshot_path,
        RUN / "first-price.json",
        RUN / "second-price.json",
        ROOT / "src" / "adtech_lab" / "auction.py",
        ROOT / "src" / "adtech_lab" / "cli.py",
        ROOT / "src" / "adtech_lab" / "common.py",
    ):
        fingerprints[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": {**environment(), "torch_loaded": "torch" in sys.modules},
        "source": str(SOURCE.relative_to(ROOT)),
        "prediction_source": source["prediction_source"],
        "configuration": BASE,
        "candidate_count": len(candidates),
        "eligible_count": len(eligible),
        "rejected_count": len(second["rejected"]),
        "reason_counts_overlapping": dict(counts),
        "mutually_exclusive_groups": dict(groups),
        "candidates_in_input_order": rows,
        "eligible_order": [row["ad_id"] for row in eligible],
        "price_trace": trace,
        "scenario_summary": [
            {
                "name": name,
                "candidate_count": case["candidate_count"],
                "configuration": case["configuration"],
                "eligible_count": case["result"]["eligible_count"],
                "winner": case["result"]["winner"],
                "runner_up": case["runner_up"]["ad_id"] if case["runner_up"] else None,
                "clearing_cpm_usd": case["result"]["clearing_cpm_usd"],
            }
            for name, case in cases.items()
        ],
        "invalid_inputs": invalid_inputs,
        "timing": timing,
        "checks": {
            "matches_saved_cli_results": True,
            "price_trace_matches": True,
            "handcrafted_expectations_match": True,
            "invalid_inputs_rejected": True,
            "repeated_calls_do_not_consume_budget_or_frequency": True,
            "source_unchanged": True,
        },
        "sha256": fingerprints,
    }
    write_json(RUN / "analysis.json", report)
    print(
        json.dumps(
            {
                "report": str((RUN / "analysis.json").relative_to(ROOT)),
                "winner": winner_id,
                "runner_up": runner["ad_id"],
                "eligible": len(eligible),
                "rejected": len(second["rejected"]),
                "first_price_cpm": first["clearing_cpm_usd"],
                "second_price_cpm": second["clearing_cpm_usd"],
                "recorded_scenarios": len(cases),
                "invalid_inputs_rejected": len(invalid_inputs),
                "timing": {key: value for key, value in timing.items() if key != "raw_seconds"},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
