"""Record local Azure-design arithmetic; never authenticate, deploy, or benchmark a GPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

from adtech_lab.common import environment, read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).resolve().parent
LAB7 = ROOT / "artifacts" / "lab7-cpu-office-20261009"
BASE = {
    "target_qps": 10_000,
    "qps_per_gpu": 2_000,
    "headroom": 0.7,
    "failures": 1,
    "gpu_hourly_cost": 3,
    "other_hourly_cost": 5,
    "successful_qps": 10_000,
}
SCENARIOS = [
    ("01-baseline", "Baseline", {}, 10_000),
    ("02-no-reserve", "No failure reserve", {"failures": 0}, 10_000),
    ("03-full-use", "Use 100% of measured capacity", {"headroom": 1.0}, 10_000),
    ("04-more-headroom", "Use only 50% of measured capacity", {"headroom": 0.5}, 10_000),
    ("05-double-peak", "Double peak; same average delivery", {"target_qps": 20_000}, 10_000),
    ("06-quiet-average", "One tenth average delivery", {"successful_qps": 1_000}, 1_000),
    ("07-late-delivery", "Failed and late delivery", {"successful_qps": 8_000}, 7_500),
    (
        "08-faster-hypothesis",
        "Hypothetical double per-GPU throughput",
        {"qps_per_gpu": 4_000},
        10_000,
    ),
    ("09-four-gpu-node", "Reserve a four-GPU node", {"failures": 4}, 10_000),
    (
        "10-correct-request-unit",
        "2,000 candidate pairs/s, not opportunities/s",
        {"qps_per_gpu": 20},
        10_000,
    ),
]
INVALID = [
    ("zero-capacity", "--qps-per-gpu", "0", "qps_per_gpu must be finite and positive"),
    ("zero-success", "--successful-qps", "0", "successful_qps must be finite and positive"),
    ("invalid-fraction", "--headroom", "1.1", "headroom must be in (0,1]"),
    ("negative-reserve", "--failures", "-1", "failures must be non-negative"),
    ("nonfinite-price", "--gpu-hourly-cost", "nan", "gpu_hourly_cost must be finite"),
    ("fractional-reserve", "--failures", "1.5", "invalid int value"),
]
LATENCY_BUDGET = [
    ("Ingress, authentication, eligibility", 10),
    ("Retrieval", 15),
    ("Online features", 10),
    ("Complete ranking work", 30),
    ("Bid policy and response construction", 5),
    ("Network and serialization", 10),
    ("Queue allowance", 10),
    ("Safety margin", 10),
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def fingerprint(paths: list[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(set(paths))
    }


def command(parameters: dict, report: Path) -> list[str]:
    args = [sys.executable, "-m", "adtech_lab", "capacity"]
    for key, value in parameters.items():
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    args.extend(["--output", str(report)])
    return args


def validate_capacity(report: dict, parameters: dict) -> None:
    usable = parameters["qps_per_gpu"] * parameters["headroom"]
    active = report["active_gpus_needed"]
    require(active * usable >= parameters["target_qps"], "Under-sized active fleet")
    require((active - 1) * usable < parameters["target_qps"], "Unnecessary active GPU")
    total = active + parameters["failures"]
    require(total == report["provisioned_gpus"], "Failure reserve was not added")
    hourly = total * parameters["gpu_hourly_cost"] + parameters["other_hourly_cost"]
    require(math.isclose(hourly, report["hourly_total_usd"]), "Incorrect hourly cost")
    expected = hourly * 1_000_000 / (parameters["successful_qps"] * 3_600)
    require(
        math.isclose(expected, report["usd_per_million_successful_requests"]),
        "Incorrect successful-delivery cost denominator",
    )


def failure_domains() -> dict:
    usable = BASE["qps_per_gpu"] * BASE["headroom"]
    cases = [
        ("One GPU lost from nine", [1] * 9, "GPU"),
        ("Four colocated GPUs lost from nine", [4, 4, 1], "node workload group"),
        ("One four-GPU node lost from twelve", [4, 4, 4], "node"),
        ("One of three zones lost from nine", [3, 3, 3], "zone"),
        ("One of three zones lost from twelve", [4, 4, 4], "zone"),
        ("Only region lost", [12], "region"),
    ]
    results = []
    for label, placement, domain in cases:
        surviving = sum(placement) - max(placement)
        results.append(
            {
                "label": label,
                "failure_domain": domain,
                "ready_gpu_workloads_by_domain": placement,
                "ready_gpu_workloads": sum(placement),
                "largest_domain_loss": max(placement),
                "surviving_gpu_workloads": surviving,
                "surviving_usable_qps": surviving * usable,
                "target_qps": BASE["target_qps"],
                "meets_steady_state_target": surviving * usable >= BASE["target_qps"],
            }
        )
    active = math.ceil(BASE["target_qps"] / usable)
    gpus_per_node = 4
    nodes = math.ceil(active / gpus_per_node) + 1
    zone_count = 3
    zone_total = active
    while (zone_total - math.ceil(zone_total / zone_count)) * usable < BASE["target_qps"]:
        zone_total += 1
    return {
        "scope": "Illustrative steady-state survivor arithmetic, not failover or RTO measurements",
        "usable_qps_per_gpu": usable,
        "cases": results,
        "whole_node_plan": {
            "active_gpu_equivalents_needed": active,
            "gpus_per_node": gpus_per_node,
            "tolerated_node_failures": 1,
            "provisioned_nodes": nodes,
            "provisioned_gpus": nodes * gpus_per_node,
            "remaining_gpus_after_node_loss": (nodes - 1) * gpus_per_node,
        },
        "balanced_zone_plan": {
            "zones": zone_count,
            "tolerated_zone_failures": 1,
            "minimum_gpu_equivalents_before_vm_rounding": zone_total,
            "largest_zone_gpu_loss": math.ceil(zone_total / zone_count),
        },
        "caveats": [
            "4/4/1 counts ready workloads; it is not a quote for three fully occupied four-GPU VMs",
            "Bill full provisioned VMs, including idle GPUs, rather than only ready workloads",
            "Pools, quota, IPs, feature stores and other dependencies must also survive",
            "No placement, slow-node routing, detection, startup or failback is tested here",
        ],
    }


def workload_and_stream() -> dict:
    opportunities = BASE["target_qps"]
    candidates = 100
    models = 2
    max_batch = 64
    impressions = 10_000
    ctr = 0.02
    cvr_given_click = 0.1
    clicks = impressions * ctr
    conversions = clicks * cvr_given_click
    events = impressions + clicks + conversions
    payload_bytes = 500
    byte_rate = events * payload_bytes
    raw_daily = byte_rate * 86_400
    return {
        "scope": "Hypothetical design inputs; no serving or Event Hubs benchmark",
        "ranking": {
            "opportunities_per_second": opportunities,
            "candidates_per_opportunity": candidates,
            "separate_models": models,
            "max_batch_per_model_call": max_batch,
            "candidate_pairs_per_second": opportunities * candidates,
            "scalar_model_scores_per_second": opportunities * candidates * models,
            "calls_per_opportunity_without_cross_request_batching": (
                math.ceil(candidates / max_batch) * models
            ),
            "model_http_calls_per_second_without_cross_request_batching": (
                opportunities * math.ceil(candidates / max_batch) * models
            ),
            "candidate_pairs_per_second_per_gpu_in_unit_trap": 2_000,
            "complete_opportunities_per_second_per_gpu_in_unit_trap": 2_000 / candidates,
        },
        "stream": {
            "impressions_per_second": impressions,
            "click_probability": ctr,
            "conversion_probability_given_click": cvr_given_click,
            "clicks_per_second": clicks,
            "conversions_per_second": conversions,
            "events_per_second": events,
            "mean_event_payload_bytes": payload_bytes,
            "raw_payload_bytes_per_second": byte_rate,
            "raw_payload_decimal_mb_per_second": byte_rate / 1_000_000,
            "raw_payload_decimal_gb_per_day": raw_daily / 1_000_000_000,
            "retention_days": 7,
            "raw_retained_payload_decimal_gb": raw_daily * 7 / 1_000_000_000,
            "full_stream_consumer_groups": 2,
            "aggregate_consumer_payload_decimal_mb_per_second": byte_rate * 2 / 1_000_000,
        },
        "limitations": [
            "Two model calls per batch assumes separate CTR/CVR endpoints, not a fused model",
            "Batch-64 capacity cannot be scaled linearly to partial batches without measurement",
            "Rates assume every opportunity yields an impression; no-fill/win rate can change this",
            "Payload sizing excludes protocol overhead, compression, replication and metadata",
            "Event Hubs tier, units, partitions, hot keys and egress limits are not selected",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(
        entry.resolve() != Path(__file__).resolve() for entry in output.iterdir()
    ):
        raise FileExistsError(f"Refusing to overwrite recorded results: {output}")
    output.mkdir(parents=True, exist_ok=True)

    started = datetime.now(UTC).isoformat()
    source_paths = [
        ROOT / "src" / "adtech_lab" / name
        for name in ("capacity.py", "common.py", "cli.py", "__main__.py")
    ] + [ROOT / "pyproject.toml", Path(__file__).resolve()]
    sources_before = fingerprint(source_paths)
    previous = read_json(LAB7 / "analysis.json")
    protected = [LAB7 / "analysis.json"]
    for base, key in ((LAB7, "artifact_sha256"), (ROOT, "prior_artifact_sha256")):
        for relative, expected in previous[key].items():
            path = base.joinpath(*PureWindowsPath(relative).parts)
            require(
                hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                f"Prior artifact changed before this run: {path}",
            )
            protected.append(path)
    prior_before = fingerprint(protected)
    write_json(
        output / "design-inputs.json",
        {
            "scope": "Local arithmetic; GPU rates and USD prices are deliberately hypothetical",
            "baseline_parameters": BASE,
            "latency_budget": [{"stage": name, "budget_ms": ms} for name, ms in LATENCY_BUDGET],
            "scenarios": [
                {
                    "scenario": slug,
                    "label": label,
                    "parameters": BASE | overrides,
                    "hypothetical_on_time_qps_for_cost": timely,
                }
                for slug, label, overrides, timely in SCENARIOS
            ],
        },
    )
    summaries = []
    for slug, label, overrides, timely in SCENARIOS:
        parameters = BASE | overrides
        folder = output / slug
        report_path = folder / "capacity.json"
        argv = command(parameters, report_path)
        write_json(
            folder / "input.json",
            {"parameters": parameters, "hypothetical_on_time_qps_for_cost": timely, "argv": argv},
        )
        process = subprocess.run(
            argv, cwd=ROOT, capture_output=True, text=True, check=True, timeout=30
        )
        report = read_json(report_path)
        console = json.loads(process.stdout)
        require(not process.stderr, f"Unexpected stderr in {slug}: {process.stderr}")
        require(console.pop("report") == str(report_path), f"Wrong report path in {slug}")
        require(console == report, f"Console/file mismatch in {slug}")
        write_json(folder / "console.json", json.loads(process.stdout))
        validate_capacity(report, parameters)
        require(0 < timely <= parameters["successful_qps"], f"Invalid goodput in {slug}")
        summaries.append(
            {
                "scenario": slug,
                "label": label,
                "target_qps": parameters["target_qps"],
                "hypothetical_qps_per_gpu": parameters["qps_per_gpu"],
                "usable_fraction": parameters["headroom"],
                "reserve_gpus": parameters["failures"],
                "active_gpus": report["active_gpus_needed"],
                "provisioned_gpus": report["provisioned_gpus"],
                "successful_qps_for_cost": parameters["successful_qps"],
                "on_time_qps_for_cost": timely,
                "hourly_usd": report["hourly_total_usd"],
                "usd_per_million_successful_requests": (
                    report["usd_per_million_successful_requests"]
                ),
                "usd_per_million_on_time_requests": (
                    report["hourly_total_usd"] * 1_000_000 / (timely * 3_600)
                ),
                "report": str(report_path.relative_to(output)),
            }
        )

    rejected = []
    for slug, option, value, message in INVALID:
        report_path = output / "invalid" / f"{slug}-capacity.json"
        argv = command(BASE, report_path) + [option, value]
        process = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=30)
        require(process.returncode == 2, f"Invalid input was not rejected: {slug}")
        require(message in process.stderr, f"Unexpected rejection in {slug}: {process.stderr}")
        require(not process.stdout and not report_path.exists(), f"Invalid success output: {slug}")
        rejection = {
            "scenario": slug,
            "argv": argv,
            "exit_code": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
            "report_created": False,
        }
        write_json(output / "invalid" / f"{slug}.json", rejection)
        rejected.append(rejection)

    domains = failure_domains()
    workload = workload_and_stream()
    require(sum(ms for _, ms in LATENCY_BUDGET) == 100, "Incorrect illustrative deadline budget")
    write_json(output / "failure-domains.json", domains)
    write_json(output / "workload-and-stream.json", workload)
    write_json(
        output / "prior-cpu-evidence.json",
        {
            "source": str((LAB7 / "analysis.json").relative_to(ROOT)),
            "scope": "Previously recorded CPU batch-1 results; not new runs or GPU inputs",
            "slo_ms": 100,
            "target_on_time_offered_percent": 99,
            "summaries": previous["summaries"],
        },
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    require(sources_before == fingerprint(source_paths), "Source changed during the run")
    require(prior_before == fingerprint(protected), "Prior evidence changed during the run")
    generated = [
        path for path in output.rglob("*") if path.is_file() and path != Path(__file__).resolve()
    ]
    analysis = {
        "status": "complete",
        "started_utc": started,
        "completed_utc": datetime.now(UTC).isoformat(),
        "environment": environment(),
        "scope": {
            "execution": "Local CPU arithmetic, not an inference throughput benchmark",
            "gpu_rates": "Hypothetical; not measured on this desktop, a 4090, or Azure",
            "prices": "Illustrative USD inputs; not a quote, bill, or selected Azure SKU",
            "azure_authenticated": False,
            "azure_resources_created": 0,
            "azure_deployment_validated": False,
            "gpu_used": False,
            "training_run": False,
            "inference_servers_started": 0,
        },
        "valid_scenarios": len(summaries),
        "rejected_invalid_inputs": len(rejected),
        "summaries": summaries,
        "failure_domain_cases": len(domains["cases"]),
        "illustrative_dsp_deadline_ms": sum(ms for _, ms in LATENCY_BUDGET),
        "source_sha256": sources_before,
        "prior_artifact_sha256": prior_before,
        "artifact_sha256": {
            str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(generated)
        },
    }
    write_json(output / "analysis.json", analysis)
    print(
        json.dumps(
            {
                "status": analysis["status"],
                "output": str(output),
                "valid_scenarios": len(summaries),
                "rejected_invalid_inputs": len(rejected),
                "baseline": summaries[0],
                "scope": analysis["scope"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
