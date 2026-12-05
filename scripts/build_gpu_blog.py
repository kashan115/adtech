"""Build Markdown and offline HTML from a verified CPU/CUDA evidence publication."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import markdown

from adtech_lab.common import read_json
from adtech_lab.criteo_experiment import file_sha256

PROJECT = Path(__file__).resolve().parents[1]


def table(headers: list[str], rows: list[list]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
        ]
    )


def code(value: object) -> str:
    return "```json\n" + json.dumps(value, indent=2, allow_nan=False) + "\n```"


def build(evidence: Path) -> tuple[Path, Path]:
    manifest = read_json(evidence / "manifest.json")
    for relative, expected in manifest["files_sha256"].items():
        if file_sha256(evidence / relative) != expected:
            raise ValueError(f"Evidence changed: {relative}")
    phases = {
        device: {
            number: read_json(evidence / device / f"lab{number}" / "outputs.json")
            for number in range(1, 9)
        }
        for device in ("cpu", "cuda")
    }
    link = "../" + evidence.resolve().relative_to(PROJECT).as_posix()
    cpu, cuda = phases["cpu"], phases["cuda"]
    gpu_events = cuda[5]["onnxruntime_executed_provider_events"]
    if not gpu_events.get("CUDAExecutionProvider"):
        raise ValueError("The GPU article requires actual ONNX CUDA execution evidence")
    training_rows = []
    for device, labs in phases.items():
        for run in labs[1]["runs"]:
            training_rows.append(
                [
                    device.upper(),
                    run["model"],
                    f"{run['training_seconds']:.2f}",
                    f"{run['holdout']['roc_auc']:.4f}",
                    f"{run['holdout']['log_loss']:.4f}",
                    f"{run['inference'][0]['p50_ms']:.4f}",
                ]
            )
    examples = read_json(evidence / "cpu" / "lab1" / "inputs.json")["examples"]
    serving_rows, retrieval_rows, worker_rows, capacity_rows = [], [], [], []
    for device, labs in phases.items():
        for name, run in labs[2]["runs"].items():
            retrieval_rows.append(
                [
                    device.upper(),
                    name,
                    f"{labs[2]['embedding_seconds']:.3f}",
                    f"{run['recall_at_k']:.4f}",
                    f"{run['single_query']['p50_ms']:.3f}",
                    f"{run['single_query']['qps']:.1f}",
                ]
            )
        for boundary, runs in (
            ("PyTorch resident", labs[5]["torch_probability_forward"]),
            ("ONNX host I/O", labs[5][f"onnxruntime_{device}"]),
            ("PyTorch HTTP", list(labs[5]["http"].values())),
        ):
            for run in runs:
                stats = run["success_latency"] if boundary == "PyTorch HTTP" else run
                serving_rows.append(
                    [
                        device.upper(),
                        boundary,
                        run["batch_size"],
                        f"{stats['p50_ms']:.4f}",
                        f"{stats['p99_ms']:.4f}",
                        f"{run['successful_examples_per_second']:.1f}"
                        if boundary == "PyTorch HTTP"
                        else f"{run['examples_per_second']:.1f}",
                    ]
                )
        for name, run in labs[7]["scenarios"].items():
            worker_rows.append(
                [
                    device.upper(),
                    name,
                    f"{100 * run['fraction_offered_successful_within_slo']:.1f}%",
                    f"{run['slo_goodput_requests_per_second']:.1f}",
                    f"{run['success_latency']['p99_ms']:.2f}",
                    run["offered_requests"] - run["outcomes"].get("ok", 0),
                ]
            )
        replica = labs[8]["replica_arithmetic_exercise"]
        capacity_rows.append(
            [
                device.upper(),
                f"{labs[8]['observed_one_worker']['slo_goodput_requests_per_second']:.2f}",
                replica["active_replicas"],
                replica["provisioned_replicas"],
                f"${replica['hourly_total_usd']:.2f}",
            ]
        )
    ranking = cpu[3]["candidates"][0]
    auction = cpu[4]
    first, second = auction["cases"]["first-price"], auction["cases"]["second-price"]
    winner = auction["worked_price"]["winner"]
    runner = auction["worked_price"]["runner_up"]
    cpu_runs = {run["model"]: run for run in cpu[1]["runs"]}
    cuda_runs = {run["model"]: run for run in cuda[1]["runs"]}
    training_observation = (
        "Measured CPU/CUDA training-time ratios (above 1 means CUDA was faster): "
    )
    training_observation += (
        "; ".join(
            f"**{kind}: "
            f"{cpu_runs[kind]['training_seconds'] / cuda_runs[kind]['training_seconds']:.2f}x**"
            for kind in cpu_runs
        )
        + ". These ratios describe this configuration and this single run."
    )
    cpu_http = cpu[5]["http"]["1"]
    gpu_http = cuda[5]["http"]["1"]
    cpu_forward = cpu[5]["torch_probability_forward"][0]["p50_ms"]
    gpu_forward = cuda[5]["torch_probability_forward"][0]["p50_ms"]
    sweep_section = (
        "This recording did not execute larger-batch or offered-load sweeps. "
        "Do not infer peak inference capacity from its 40 requests/s trial."
    )
    sweep_path = evidence / "inference-sweep" / "outputs.json"
    if sweep_path.exists():
        relative = str(sweep_path.relative_to(evidence))
        if relative not in manifest["files_sha256"]:
            raise ValueError("Inference sweep is missing from the evidence manifest")
        sweep = read_json(sweep_path)
        paired = {}
        for row in sweep["resident"]:
            paired.setdefault((row["model"], row["batch_size"]), {})[row["device"]] = row
        comparison_rows = []
        crossovers = {}
        for (kind, batch), devices in paired.items():
            host, gpu = devices["cpu"], devices["cuda"]
            ratio = gpu["median_examples_per_second"] / host["median_examples_per_second"]
            comparison_rows.append(
                [
                    kind,
                    batch,
                    f"{host['median_p50_ms']:.4f}",
                    f"{gpu['median_p50_ms']:.4f}",
                    f"{host['median_examples_per_second']:.1f}",
                    f"{gpu['median_examples_per_second']:.1f}",
                    f"{ratio:.2f}x",
                ]
            )
            if ratio > 1:
                crossovers[kind] = min(batch, crossovers.get(kind, batch))
        observed = (
            "; ".join(
                f"**{kind}: first tested batch with higher CUDA examples/s = {batch}**"
                for kind, batch in crossovers.items()
            )
            or "No tested model/batch had higher CUDA examples/s."
        )
        http_rows = []
        for row in sweep["http"]:
            http_rows.append(
                [
                    row["device"],
                    row["batch_size"],
                    row["arrival_rate_requests_per_second"],
                    f"{100 * row['fraction_offered_successful_within_slo']:.1f}%",
                    f"{row['slo_goodput_requests_per_second']:.1f}",
                    f"{row['success_latency']['p99_ms']:.2f}",
                    row["offered_requests"] - row["outcomes"].get("ok", 0),
                ]
            )
        sweep_section = (
            "### The follow-up we actually ran: more work, then more traffic\n\n"
            "Think of a CPU as a nearby fast clerk and the GPU as a large workshop. "
            "Sending one tiny job to the workshop can cost more than doing it locally. "
            "Sending a box of independent jobs can spread that setup cost. "
            "That is an analogy, not a measured breakdown of kernel costs.\n\n"
            "We reused the **same CPU-trained logistic, MLP and DLRM checkpoints** "
            "on both devices. These are larger existing inference workloads, not "
            "newly enlarged architectures. We supplied 4,096 distinct held-out source "
            "rows, rather than silently repeating 64 rows. "
            f"Each batch has {sweep['input']['repeats']} resident trials, "
            f"{sweep['input']['warmup']} warmups and "
            f"{sweep['input']['iterations']} timed calls per trial. "
            "Batch order reverses on alternating trials; device order is not randomized. "
            "CPU uses four threads. Float32 weights, preprocessing and numerical "
            "prediction parity are checked.\n\n"
            + table(
                [
                    "Model",
                    "Batch",
                    "CPU p50 ms",
                    "CUDA p50 ms",
                    "CPU examples/s",
                    "CUDA examples/s",
                    "CUDA / CPU throughput",
                ],
                comparison_rows,
            )
            + "\n\n"
            + observed
            + ". "
            "The table reports median trial p50 and median trial throughput. "
            "These use different summaries: throughput uses total measured time, "
            "not the reciprocal of p50. A first tested win is not a universal "
            "crossover, and an isolated win need not hold at every larger batch. "
            "Per-trial results and min/max throughput remain in the "
            f"[sweep output]({link}/inference-sweep/outputs.json); "
            f"[inputs and hashes]({link}/inference-sweep/inputs.json) pin the workload.\n\n"
            "**Now put the workshop behind the web counter.** We served the MLP "
            "through real loopback HTTP, one worker per point, one CPU thread per "
            "worker, batches 1/64, and 40/160/640 offered requests/s. "
            "The service contract still caps batches at 64; the 4,096-row "
            "resident test is not a supported HTTP request. "
            "Each point lasts only six seconds and runs once. "
            "A timely response means within 100 ms of its scheduled arrival; "
            "client admission drops and HTTP failures count against offered work.\n\n"
            + table(
                [
                    "Device",
                    "Batch",
                    "Offered req/s",
                    "Offered timely",
                    "Timely req/s",
                    "Success p99 ms",
                    "Non-ok",
                ],
                http_rows,
            )
            + "\n\n**Read the two tables separately.** More resident examples/s "
            "does not promise lower HTTP latency. Raw-feature preprocessing, Python, "
            "scheduling and queues still matter; this run does not attribute each "
            "component's cost. One request at batch 64 contains 64 examples. "
            "Do not compare its request rate to batch-1 examples/s. "
            "Success-only p99 can hide rejected work, so read timely fraction and "
            "non-ok counts beside it. These finite offered rates test load response, "
            "**not certified saturation or maximum capacity**.\n\n"
            "This is a shared Windows workstation, not an isolated benchmark host. "
            "Background applications, clocks and temperature were not controlled. "
            "Three short resident trials are not confidence intervals. No "
            "quantization, CUDA graphs, TensorRT or compiled/fused model optimization "
            "was tested. The result is a workload-specific observation, not a GPU "
            "purchase or cloud sizing recommendation."
        )
    values = {
        "run_id": manifest["run_id"],
        "evidence": link,
        "driver": str(manifest["hardware"]["driver"]),
        "python_version": cpu[1]["environment"]["python"],
        "environment_note": (
            f"Recorded NumPy versions: CPU training **{cpu[1]['environment']['numpy']}**, "
            f"CUDA training **{cuda[1]['environment']['numpy']}**, "
            f"CPU serving **{cpu[5]['environment']['numpy']}**, "
            f"CUDA serving **{cuda[5]['environment']['numpy']}**."
        ),
        "sample_reuse_note": (
            "The December refresh copied the verified November `train.txt` and "
            "`source.json` into its fresh data folder, preserving the original "
            "download receipt, then ran with `-SkipDownload -InferenceSweep`. "
            "It did not download the archive again."
            if manifest["run_id"] == "rtx4090-20261204"
            else "This recording's source receipt records the original bounded download."
        ),
        "sweep_section": sweep_section,
        "source_receipt": code(
            {
                key: cpu[1]["source"][key]
                for key in (
                    "rows",
                    "sample_bytes",
                    "compressed_bytes_read",
                    "sample_sha256",
                    "full_archive_checksum_verified",
                )
            }
        ),
        "feature_example": code(
            {
                "source_row_1_based": examples[0]["source_row_1_based"],
                "observed_click": examples[0]["observed_click"],
                "record": examples[0]["record"],
            }
        ),
        "training_table": table(
            [
                "Device",
                "Model",
                "Train seconds",
                "Holdout AUC",
                "Log loss",
                "Batch-1 forward p50 ms",
            ],
            training_rows,
        ),
        "training_observation": training_observation,
        "prediction_example": code(
            {
                device: {
                    "source_row_1_based": read_json(evidence / device / "lab1" / "inputs.json")[
                        "examples"
                    ][0]["source_row_1_based"],
                    "predictions": read_json(evidence / device / "lab1" / "inputs.json")[
                        "examples"
                    ][0]["predicted_click_probability"],
                }
                for device in phases
            }
        ),
        "retrieval_table": table(
            ["Encoder", "CPU index", "Encode seconds", "Recall@100", "Search p50 ms", "Search QPS"],
            retrieval_rows,
        ),
        "ranking_example": code(
            {
                "cpu_pipeline_top_candidate": ranking,
                "source_row_1_based": cpu[3]["candidate_source_rows"][ranking["ad"]["ad_id"]],
                "worked_expected_cpm": 1000 * ranking["p_ctr"] * ranking["ad"]["bid_usd"],
            }
        ),
        "auction_example": code(
            {
                "cpu_pipeline": {
                    "eligible_count": second["eligible_count"],
                    "winner": second["winner"],
                    "winner_expected_cpm": winner["expected_cpm_usd"],
                    "winner_quality": winner["ad"]["quality"],
                    "runner_expected_cpm": runner["expected_cpm_usd"],
                    "runner_quality": runner["ad"]["quality"],
                    "first_price_cpm": first["clearing_cpm_usd"],
                    "second_price_cpm": second["clearing_cpm_usd"],
                    "no_fill_winner": auction["cases"]["no-fill"]["winner"],
                }
            }
        ),
        "serving_table": table(
            ["Device", "Boundary", "Batch", "p50 ms", "p99 ms", "Examples/s"],
            serving_rows,
        ),
        "gpu_proof": (
            "The separate ONNX provider audit recorded these executed node events "
            "(profiling was outside the timed benchmark):\n\n"
            + code(gpu_events)
            + "\n\nAny CPU node events represent explicitly visible graph partitioning, "
            "not a claim that the whole graph ran on GPU. The timed session verifies "
            "that the requested provider initializes; no provider-level CPU fallback "
            "is silently accepted."
        ),
        "serving_observation": (
            f"For this tiny logistic model, batch-1 PyTorch median forward latency was "
            f"**{cpu_forward:.4f} ms CPU** and **{gpu_forward:.4f} ms CUDA**. "
            f"At the fixed 40 requests/s offer, observed batch-1 HTTP timely goodput was "
            f"**{cpu_http['slo_goodput_requests_per_second']:.2f} CPU** versus "
            f"**{gpu_http['slo_goodput_requests_per_second']:.2f} CUDA requests/s**. "
            "A low-rate trial cannot establish peak throughput. Interpret each timing "
            "boundary separately; do not generalize these results to larger models."
        ),
        "cpu_gpu_explainer_table": table(
            ["Measurement", "CPU", "RTX 4090"],
            [
                [
                    "Logistic inference, batch 1, median",
                    f"{cpu_forward:.2f} ms",
                    f"{gpu_forward:.2f} ms",
                ],
                [
                    "ONNX inference, batch 1, median",
                    f"{cpu[5]['onnxruntime_cpu'][0]['p50_ms']:.2f} ms",
                    f"{cuda[5]['onnxruntime_cuda'][0]['p50_ms']:.2f} ms",
                ],
                [
                    "HTTP inference, batch 1, median",
                    f"{cpu_http['success_latency']['p50_ms']:.2f} ms",
                    f"{gpu_http['success_latency']['p50_ms']:.2f} ms",
                ],
                *[
                    [
                        f"{kind.upper()} training",
                        f"{cpu_runs[kind]['training_seconds']:.2f} seconds",
                        f"{cuda_runs[kind]['training_seconds']:.2f} seconds",
                    ]
                    for kind in ("mlp", "dlrm")
                ],
            ],
        ),
        "feedback_example": code(
            {
                key: cpu[6][key]
                for key in (
                    "event_count",
                    "totals",
                    "duplicate_append_insertions",
                    "second_consumer_new_applications",
                    "observed_click_rate",
                    "sample_events",
                )
            }
        ),
        "worker_table": table(
            [
                "Device",
                "Scenario",
                "Offered within 100 ms",
                "Timely req/s",
                "Success p99 ms",
                "Non-ok",
            ],
            worker_rows,
        ),
        "capacity_table": table(
            [
                "Observed device",
                "Timely req/s",
                "Illustrative active",
                "With reserve",
                "Assumed $/hour",
            ],
            capacity_rows,
        ),
        "input_output_links": table(
            ["Lab", "CPU input", "CPU output", "CUDA-path input", "CUDA-path output"],
            [
                [
                    number,
                    *[
                        f"[{kind}.json]({link}/{device}/lab{number}/{kind}.json)"
                        for device in ("cpu", "cuda")
                        for kind in ("inputs", "outputs")
                    ],
                ]
                for number in range(1, 9)
            ],
        ),
    }
    template = (PROJECT / "blog" / "gpu-ad-platform.template.md").read_text(encoding="utf-8")
    article = re.sub(r"\{\{(\w+)\}\}", lambda match: values[match[1]], template)
    if "{{" in article:
        raise ValueError("Unresolved article template field")
    markdown_path = PROJECT / "blog" / "gpu-ad-platform.md"
    markdown_path.write_text(article, encoding="utf-8")
    body = markdown.markdown(article, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    html_path = markdown_path.with_suffix(".html")
    html_path.write_text(
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Eight ad-platform labs on an RTX 4090</title><style>"
        ":root{color-scheme:light;--ink:#203147;--accent:#246d55}"
        "*{box-sizing:border-box}body{margin:0;background:#fffdf5;color:var(--ink);"
        "font:18px/1.7 system-ui,sans-serif}main{max-width:1120px;padding:36px 24px;"
        "margin:auto}h1{font-size:clamp(2rem,5vw,3.7rem);line-height:1.13}"
        "h2{border-top:2px solid #d5d9cf;padding-top:32px;margin-top:55px;line-height:1.3}"
        "h3{line-height:1.35}a{color:#175b89;text-underline-offset:3px}"
        "a:focus-visible{outline:3px solid #ae622e;outline-offset:3px}"
        "img{max-width:100%;height:auto}"
        "p:has(>a>img){max-width:100%;overflow-x:auto;padding:6px 0 12px}"
        "p>a:has(>img){display:block;min-width:960px}"
        "p>a>img{display:block;width:100%}"
        "p>a:has(>img):focus-visible{outline-offset:-3px}"
        "pre{padding:18px;background:#edf0e9;"
        "border-left:4px solid var(--accent);overflow:auto;font-size:14px;line-height:1.55}"
        "code{overflow-wrap:anywhere}pre code{overflow-wrap:normal}"
        "table{border-collapse:collapse;display:block;max-width:100%;overflow:auto;"
        "font-size:14px;margin:24px 0}th,td{padding:10px 12px;border:1px solid #ccd3cb;"
        "text-align:left}th{background:#e8eee5}tr:nth-child(even){background:#f5f6ef}"
        ".toc{border:1px dashed var(--accent);padding:16px 25px;background:#f1f4ec}"
        ".toc ul{padding-left:22px}.skip{position:absolute;left:8px;top:-60px}"
        ".skip:focus{top:8px;background:white;padding:8px}"
        "footer{padding-top:30px;font-size:14px;border-top:1px solid #ccd3cb}"
        "@media(max-width:600px){main{padding:24px 14px}body{font-size:16px}}"
        "@media print{body{background:white;font-size:11pt}main{max-width:none;padding:0}"
        "p:has(>a>img){overflow:visible}p>a:has(>img){min-width:0}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}table{font-size:9pt;overflow:visible}"
        "h2,h3{break-after:avoid}.toc,.skip{display:none}a{color:inherit}}"
        '</style></head><body><a class="skip" href="#content">Skip to article</a>'
        '<main id="content">'
        + body
        + "<footer>Evidence run: "
        + html.escape(manifest["run_id"])
        + ". Criteo data-derived examples: CC BY-NC-SA 4.0. "
        "Original illustration. No remote assets or tracking.</footer></main></body></html>\n",
        encoding="utf-8",
    )
    (PROJECT / "blog" / "gpu-ad-platform.evidence.json").write_text(
        json.dumps(
            {
                "run_id": manifest["run_id"],
                "evidence": link,
                "manifest_sha256": file_sha256(evidence / "manifest.json"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return markdown_path, html_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    for path in build(args.evidence):
        print(path)
