from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from adtech_lab.common import read_json, write_json


def _train(args: argparse.Namespace) -> dict:
    from adtech_lab.data import load_criteo, synthetic_dataset
    from adtech_lab.training import train_comparison

    if args.criteo and args.target != "ctr":
        raise ValueError("Criteo contains click labels, not CVR labels; use --synthetic for CVR")
    dataset = (
        load_criteo(args.criteo, args.rows, args.buckets)
        if args.criteo
        else synthetic_dataset(args.rows, args.buckets, args.seed, args.target)
    )
    report = train_comparison(
        dataset,
        args.output,
        buckets=args.buckets,
        models=tuple(args.models),
        devices=tuple(args.devices),
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        threads=args.threads,
        iterations=args.iterations,
        warmup=args.warmup,
    )
    return {
        "report": str(Path(args.output) / "comparison.json"),
        "data_source": report["data_source"],
        "runs": [
            {
                "model": run["model"],
                "device": run["device"],
                "checkpoint": run["checkpoint"],
                "holdout": run["holdout"],
            }
            for run in report["runs"]
        ],
    }


def _retrieve(args: argparse.Namespace) -> dict:
    from adtech_lab.retrieval import benchmark_retrieval

    report = benchmark_retrieval(
        ads=args.ads,
        users=args.users,
        dimensions=args.dimensions,
        k=args.k,
        queries=args.queries,
        backend=args.backend,
        index_kind=args.index,
        ef_search=args.ef_search,
        neighbors=args.neighbors,
        query_batch=args.query_batch,
        threads=args.threads,
        seed=args.seed,
        output_dir=args.output,
    )
    return {
        "report": str(Path(args.output) / "retrieval.json"),
        "recall_at_k": report["recall_at_k"],
        "single_query": report["single_query"],
        "memory": report["memory"],
    }


def _rank(args: argparse.Namespace) -> dict:
    from adtech_lab.ranking import ranking_demo

    ids = None
    if args.retrieval_report:
        retrieved = read_json(args.retrieval_report)["first_user_candidates"]
        if len(retrieved) < args.candidates:
            raise ValueError("The retrieval report contains fewer IDs than --candidates")
        ids = retrieved[: args.candidates]
    report = ranking_demo(args.candidates, args.seed, args.ctr_checkpoint, args.cvr_checkpoint, ids)
    write_json(args.output, report)
    return {
        "report": args.output,
        "prediction_source": report["prediction_source"]["kind"],
        "candidate_count": report["candidate_count"],
        "top_ads": [item["ad"]["ad_id"] for item in report["candidates"][:5]],
    }


def _auction(args: argparse.Namespace) -> dict:
    from adtech_lab.auction import RankedAd, run_auction

    report = read_json(args.candidates)
    result = run_auction(
        [RankedAd.from_dict(value) for value in report["candidates"]],
        country=args.country,
        rule=args.rule,
        floor_cpm_usd=args.floor_cpm,
        quality_exponent=args.quality_exponent,
        score_increment=args.score_increment,
    )
    write_json(args.output, result)
    return {"report": args.output, **result}


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from adtech_lab.serving import ServiceSettings, create_app

    settings = ServiceSettings(
        args.checkpoint,
        args.device,
        args.threads,
        args.max_queue,
        args.timeout_ms,
        args.delay_ms,
        args.fail_every,
    )
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")


def _export(args: argparse.Namespace) -> dict:
    from adtech_lab.exporting import export_checkpoint

    return export_checkpoint(args.checkpoint, args.output, args.max_batch, args.queue_delay_us)


def _load(args: argparse.Namespace) -> dict:
    from adtech_lab.loadgen import run_load

    results = []
    for batch in args.batch_sizes:
        results.append(
            asyncio.run(
                run_load(
                    args.urls,
                    batch_size=batch,
                    duration=args.duration,
                    rate=args.rate,
                    concurrency=args.concurrency,
                    timeout=args.timeout,
                    slo_ms=args.slo_ms,
                    policy=args.policy,
                    circuit_failures=args.circuit_failures,
                    protocol=args.protocol,
                    model_name=args.model,
                    checkpoint=args.checkpoint,
                )
            )
        )
    write_json(args.output, {"benchmarks": results})
    return {
        "report": args.output,
        "benchmarks": [
            {
                "batch_size": report["batch_size"],
                "successful_requests_per_second": report["successful_requests_per_second"],
                "success_latency": report["success_latency"],
                "outcomes": report["outcomes"],
                "fraction_offered_successful_within_slo": report[
                    "fraction_offered_successful_within_slo"
                ],
            }
            for report in results
        ],
    }


def _parity(args: argparse.Namespace) -> dict:
    from adtech_lab.loadgen import check_triton_parity

    report = asyncio.run(
        check_triton_parity(args.url, args.checkpoint, args.model, args.atol, args.rtol)
    )
    write_json(args.output, report)
    return {"report": args.output, **report}


def _feedback(args: argparse.Namespace) -> dict:
    from adtech_lab.feedback import FeedbackStore, demo_events

    report = {"transport": args.transport}
    if args.operation in {"demo", "publish"}:
        events = demo_events(
            args.impressions, user_id=args.user_id, ad_id=args.ad_id, seed=args.seed
        )
        if args.transport == "kafka":
            from adtech_lab.kafka import publish

            report["producer"] = publish(events, args.topic)
        else:
            with FeedbackStore(args.database) as store:
                report["producer"] = {"published": store.append(events)}
    if args.operation in {"demo", "consume"}:
        if args.transport == "kafka":
            from adtech_lab.kafka import consume

            report["consumer"] = consume(
                args.database, args.topic, args.group, args.max_events, args.idle_seconds
            )
        else:
            with FeedbackStore(args.database) as store:
                report["consumer"] = store.consume(args.max_events, args.group)
    with FeedbackStore(args.database) as store:
        report["features"] = store.features(args.user_id, args.ad_id)
    write_json(args.output, report)
    return {"report": args.output, **report}


def _distributed(args: argparse.Namespace) -> dict:
    from adtech_lab.distributed import distributed_experiment

    report = distributed_experiment(
        args.checkpoint,
        args.output,
        workers=args.workers,
        base_port=args.base_port,
        device=args.device,
        duration=args.duration,
        rate=args.rate,
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        timeout=args.timeout,
        slo_ms=args.slo_ms,
        queue_size=args.max_queue,
        slow_worker_ms=args.slow_worker_ms,
        kill_worker_after=args.kill_worker_after,
        policy=args.policy,
        circuit_failures=args.circuit_failures,
    )
    return {
        "report": str(Path(args.output) / "distributed.json"),
        "outcomes": report["outcomes"],
        "success_latency": report["success_latency"],
        "slo_goodput_requests_per_second": report["slo_goodput_requests_per_second"],
        "workers": report["workers"],
    }


def _capacity(args: argparse.Namespace) -> dict:
    from adtech_lab.capacity import estimate_capacity

    result = estimate_capacity(
        args.target_qps,
        args.qps_per_gpu,
        args.headroom,
        args.failures,
        args.gpu_hourly_cost,
        args.other_hourly_cost,
        args.successful_qps,
    )
    write_json(args.output, result)
    return {"report": args.output, **result}


def _demo(args: argparse.Namespace) -> dict:
    from adtech_lab.auction import RankedAd, run_auction
    from adtech_lab.feedback import FeedbackStore, demo_events
    from adtech_lab.ranking import ranking_demo
    from adtech_lab.retrieval import benchmark_retrieval

    output = Path(args.output)
    retrieval = benchmark_retrieval(
        ads=2000,
        users=100,
        dimensions=32,
        k=100,
        queries=10,
        backend="numpy",
        index_kind="flat",
        seed=args.seed,
        output_dir=output / "retrieval",
    )
    ranking = ranking_demo(100, args.seed, candidate_ids=retrieval["first_user_candidates"])
    write_json(output / "ranking.json", ranking)
    auction = run_auction([RankedAd.from_dict(value) for value in ranking["candidates"]])
    write_json(output / "auction.json", auction)
    features = None
    if auction["winner"] is not None:
        with FeedbackStore(output / "feedback.sqlite") as store:
            events = demo_events(25, ad_id=auction["winner"], seed=args.seed)
            store.append(events)
            store.consume(10_000)
            features = store.features("user-0", auction["winner"])
    result = {
        "mode": "synthetic CPU demonstration; no trained predictions or real ads",
        "retrieved_candidates": len(retrieval["first_user_candidates"]),
        "ranked_candidates": ranking["candidate_count"],
        "auction": auction,
        "online_features": features,
        "next_training_step": "Use train --synthetic; event labels are not automatically retrained",
    }
    write_json(output / "demo.json", result)
    return {"report": str(output / "demo.json"), **result}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Your Own Ad Platform: eight educational labs"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Lab 1/3: train CTR or synthetic conditional CVR models")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--criteo", help="User-supplied, labeled, uncompressed Criteo TSV")
    train.add_argument("--target", choices=["ctr", "cvr"], default="ctr")
    train.add_argument("--rows", type=int, default=4096)
    train.add_argument(
        "--models",
        nargs="+",
        choices=["logistic", "mlp", "dlrm"],
        default=["logistic", "mlp", "dlrm"],
    )
    train.add_argument("--devices", nargs="+", default=["cpu"])
    train.add_argument("--buckets", type=int, default=1024)
    train.add_argument("--embedding-dim", type=int, default=16)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--iterations", type=int, default=50)
    train.add_argument("--warmup", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output", default="artifacts/checkpoints")
    train.set_defaults(handler=_train)

    retrieve = sub.add_parser(
        "retrieve", help="Lab 2: synthetic embeddings and exact/FAISS retrieval"
    )
    for flag, default in [
        ("ads", 100_000),
        ("users", 10_000),
        ("dimensions", 64),
        ("k", 100),
        ("queries", 200),
        ("ef-search", 128),
        ("neighbors", 32),
        ("query-batch", 32),
        ("threads", 4),
        ("seed", 42),
    ]:
        retrieve.add_argument(f"--{flag}", type=int, default=default)
    retrieve.add_argument("--backend", choices=["faiss", "numpy"], default="faiss")
    retrieve.add_argument("--index", choices=["flat", "hnsw"], default="hnsw")
    retrieve.add_argument("--output", default="artifacts/retrieval")
    retrieve.set_defaults(handler=_retrieve)

    rank = sub.add_parser("rank", help="Lab 3: expected-value ranking over candidate ads")
    rank.add_argument("--candidates", type=int, default=100)
    rank.add_argument("--seed", type=int, default=42)
    rank.add_argument("--retrieval-report")
    rank.add_argument("--ctr-checkpoint")
    rank.add_argument("--cvr-checkpoint")
    rank.add_argument("--output", default="artifacts/ranking.json")
    rank.set_defaults(handler=_rank)

    auction = sub.add_parser(
        "auction", help="Lab 4: eligibility and quality-adjusted single-slot pricing"
    )
    auction.add_argument(
        "--candidates", default="artifacts/ranking.json", help="Ranking JSON report"
    )
    auction.add_argument("--country", default="US")
    auction.add_argument("--rule", choices=["first-price", "second-price"], default="second-price")
    auction.add_argument("--floor-cpm", type=float, default=0.5)
    auction.add_argument("--quality-exponent", type=float, default=1)
    auction.add_argument("--score-increment", type=float, default=0)
    auction.add_argument("--output", default="artifacts/auction.json")
    auction.set_defaults(handler=_auction)

    serve = sub.add_parser("serve", help="Lab 5: loopback PyTorch HTTP inference service")
    serve.add_argument("--checkpoint", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="cpu")
    serve.add_argument("--threads", type=int, default=1)
    serve.add_argument("--max-queue", type=int, default=32)
    serve.add_argument("--timeout-ms", type=float, default=1000)
    serve.add_argument(
        "--delay-ms", type=float, default=0, help="Lab-only per-request slow-worker fault"
    )
    serve.add_argument(
        "--fail-every", type=int, default=0, help="Lab-only error injection; 0 disables"
    )
    serve.set_defaults(handler=_serve)

    export = sub.add_parser(
        "export", help="Lab 5: ONNX export/parity and Triton repository templates"
    )
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", default="artifacts/models")
    export.add_argument("--max-batch", type=int, default=64)
    export.add_argument(
        "--queue-delay-us", type=int, default=200, help="-1 disables dynamic batching"
    )
    export.set_defaults(handler=_export)

    def load_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--duration", type=float, default=10)
        command.add_argument("--rate", type=float, default=100, help="Offered HTTP requests/second")
        command.add_argument("--concurrency", type=int, default=64, help="Client admission bound")
        command.add_argument("--timeout", type=float, default=0.5, help="HTTP timeout in seconds")
        command.add_argument("--slo-ms", type=float, default=100)
        command.add_argument(
            "--policy", choices=["round-robin", "least-loaded"], default="least-loaded"
        )
        command.add_argument(
            "--circuit-failures", type=int, default=3, help="0 disables circuit breaking"
        )

    load = sub.add_parser(
        "load", help="Lab 5/7: fixed-rate HTTP load with latency and failure accounting"
    )
    load_options(load)
    load.add_argument("--urls", nargs="+", default=["http://127.0.0.1:8000"])
    load.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32, 64])
    load.add_argument("--protocol", choices=["torch", "triton"], default="torch")
    load.add_argument("--model", default="ctr_onnx", help="Triton model name")
    load.add_argument("--checkpoint", help="Required for Triton preprocessing")
    load.add_argument("--output", default="artifacts/load.json")
    load.set_defaults(handler=_load)

    parity = sub.add_parser(
        "parity", help="Lab 5: compare Triton probabilities with a PyTorch checkpoint"
    )
    parity.add_argument("--url", default="http://127.0.0.1:8000")
    parity.add_argument("--checkpoint", required=True)
    parity.add_argument("--model", default="ctr_trt")
    parity.add_argument("--atol", type=float, default=1e-4)
    parity.add_argument("--rtol", type=float, default=1e-3)
    parity.add_argument("--output", default="artifacts/parity.json")
    parity.set_defaults(handler=_parity)

    feedback = sub.add_parser(
        "feedback", help="Lab 6: durable events and idempotent online features"
    )
    feedback.add_argument("operation", choices=["demo", "publish", "consume", "show"])
    feedback.add_argument("--transport", choices=["sqlite", "kafka"], default="sqlite")
    feedback.add_argument("--database", default="artifacts/feedback.sqlite")
    feedback.add_argument("--impressions", type=int, default=100)
    feedback.add_argument("--user-id", default="user-0")
    feedback.add_argument("--ad-id", default="ad-000000")
    feedback.add_argument("--topic", default="ad-events")
    feedback.add_argument("--group", default="online-features-v1")
    feedback.add_argument("--max-events", type=int, default=10_000)
    feedback.add_argument("--idle-seconds", type=float, default=10)
    feedback.add_argument("--seed", type=int, default=42)
    feedback.add_argument("--output", default="artifacts/feedback.json")
    feedback.set_defaults(handler=_feedback)

    distributed = sub.add_parser(
        "distributed", help="Lab 7: run, measure, and stop owned worker processes"
    )
    load_options(distributed)
    distributed.add_argument("--checkpoint", required=True)
    distributed.add_argument("--workers", type=int, default=2)
    distributed.add_argument("--base-port", type=int, default=8100)
    distributed.add_argument("--device", default="cpu")
    distributed.add_argument("--batch-size", type=int, default=1)
    distributed.add_argument("--max-queue", type=int, default=32)
    distributed.add_argument("--slow-worker-ms", type=float, default=0)
    distributed.add_argument(
        "--kill-worker-after", type=float, help="Terminate owned worker 0 at this second"
    )
    distributed.add_argument("--output", default="artifacts/distributed")
    distributed.set_defaults(handler=_distributed)

    capacity = sub.add_parser(
        "capacity", help="Lab 8: capacity and cost from user-supplied measurements"
    )
    capacity.add_argument("--target-qps", type=float, required=True)
    capacity.add_argument(
        "--qps-per-gpu", type=float, required=True, help="Measured SLO-compliant request QPS"
    )
    capacity.add_argument(
        "--headroom", type=float, default=0.7, help="Usable fraction of measured capacity"
    )
    capacity.add_argument("--failures", type=int, default=1)
    capacity.add_argument("--gpu-hourly-cost", type=float, required=True)
    capacity.add_argument("--other-hourly-cost", type=float, default=0)
    capacity.add_argument("--successful-qps", type=float, required=True)
    capacity.add_argument("--output", default="artifacts/capacity.json")
    capacity.set_defaults(handler=_capacity)

    demo = sub.add_parser(
        "demo", help="Small synthetic CPU path: retrieve -> rank -> auction -> feedback"
    )
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--output", default="artifacts/demo")
    demo.set_defaults(handler=_demo)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except ModuleNotFoundError as error:
        extras = {
            "torch": "ml",
            "faiss": "retrieval",
            "fastapi": "serve",
            "uvicorn": "serve",
            "httpx": "serve",
            "psutil": "serve",
            "onnx": "export",
            "onnxruntime": "export",
            "confluent_kafka": "kafka",
        }
        extra = extras.get(error.name)
        if extra is None:
            raise
        parser.exit(
            2,
            f"Missing optional dependency {error.name}. "
            f'Install: python -m pip install -e ".[{extra}]"\n',
        )
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")
    else:
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False))
