"""Replay this saved Lab 2 experiment without rebuilding its HNSW graph."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from adtech_lab.common import environment, latency_summary, read_json, write_json
from adtech_lab.retrieval import NumpyIndex, recall_at_k

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
K = 100
BATCH = 32
THREADS = 4
SEARCH_BUDGETS = (128, 512, 1024)


def measure(index, queries, expected):
    for query in queries[:10]:
        index.search(query[None, :], K)
    found = np.empty(expected.shape, dtype=np.int64)
    seconds = []
    started = time.perf_counter()
    for row, query in enumerate(queries):
        before = time.perf_counter()
        _, labels = index.search(query[None, :], K)
        seconds.append(time.perf_counter() - before)
        found[row] = labels[0]
    elapsed = time.perf_counter() - started
    if (found < 0).any() or (found >= index.ntotal).any():
        raise ValueError("Search returned an invalid candidate ID")
    if (np.diff(np.sort(found, axis=1), axis=1) == 0).any():
        raise ValueError("Search returned duplicate candidates")
    batch_seconds = []
    started = time.perf_counter()
    for offset in range(0, len(queries), BATCH):
        before = time.perf_counter()
        index.search(queries[offset : offset + BATCH], K)
        batch_seconds.append(time.perf_counter() - before)
    batch_elapsed = time.perf_counter() - started
    hits = np.fromiter(
        (
            len(set(actual.tolist()) & set(truth.tolist()))
            for actual, truth in zip(found, expected, strict=True)
        ),
        dtype=np.int32,
        count=len(queries),
    )
    result = {
        "recall_at_100": recall_at_k(found, expected),
        "queries_at_or_above_95_hits": int((hits >= 95).sum()),
        "minimum_hits": int(hits.min()),
        "median_hits": float(np.median(hits)),
        "first_user_hits": int(hits[0]),
        "single_query": {**latency_summary(seconds), "qps": len(queries) / elapsed},
        "batched_queries": {
            "batch_size": BATCH,
            "batch_latency": latency_summary(batch_seconds),
            "qps": len(queries) / batch_elapsed,
        },
    }
    return result, found, np.asarray(seconds), np.asarray(batch_seconds), hits


def main():
    faiss.omp_set_num_threads(THREADS)
    ads = np.load(ROOT / "flat" / "ads.npy", allow_pickle=False)
    users = np.load(ROOT / "flat" / "users.npy", allow_pickle=False)
    if ads.shape != (100_000, 64) or users.shape != (10_000, 64):
        raise ValueError("This recorded experiment requires 100K ads, 10K users and 64 dimensions")
    for name, vectors in (("ads", ads), ("users", users)):
        if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError(f"{name}: expected finite float32 embeddings")
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6, rtol=0)
        np.testing.assert_array_equal(
            vectors, np.load(ROOT / "hnsw" / f"{name}.npy", allow_pickle=False)
        )
    flat = faiss.read_index(str(ROOT / "flat" / "ads.faiss"))
    graph = faiss.read_index(str(ROOT / "hnsw" / "ads.faiss"))
    for index in (flat, graph):
        if (
            index.metric_type != faiss.METRIC_INNER_PRODUCT
            or index.d != 64
            or index.ntotal != len(ads)
        ):
            raise ValueError("The saved index has the wrong metric, dimension or population")
        np.testing.assert_array_equal(index.reconstruct_n(0, len(ads)), ads)
    ground_truth = np.concatenate(
        [
            flat.search(users[offset : offset + BATCH], K)[1]
            for offset in range(0, len(users), BATCH)
        ]
    )
    numpy_scores, numpy_ids = NumpyIndex(ads).search(users[:3], K)
    faiss_scores, faiss_ids = flat.search(users[:3], K)
    np.testing.assert_array_equal(numpy_ids, faiss_ids)
    np.testing.assert_allclose(numpy_scores, faiss_scores, atol=2e-6, rtol=0)
    original = {name: read_json(ROOT / name / "retrieval.json") for name in ("flat", "hnsw")}
    for name, index in (("flat", flat), ("hnsw", graph)):
        actual = index.search(users[:1], K)[1][0].tolist()
        if actual != original[name]["first_user_candidates"]:
            raise ValueError(f"{name}: reloaded first-user candidates differ from the CLI report")

    arrays = {"exact_top100_ids": ground_truth}
    runs = []
    boundary_cases = []
    for label, index, budget in (
        ("flat", flat, None),
        *((f"hnsw_ef{value}", graph, value) for value in SEARCH_BUDGETS),
    ):
        if budget is not None:
            index.hnsw.efSearch = budget
        result, found, seconds, batch_seconds, hits = measure(index, users, ground_truth)
        result.update({"name": label, "ef_search": budget})
        runs.append(result)
        arrays[f"{label}_top100_ids"] = found
        arrays[f"{label}_single_query_seconds"] = seconds
        arrays[f"{label}_batch_seconds"] = batch_seconds
        arrays[f"{label}_hits"] = hits
        if budget is None:
            for row in np.flatnonzero(hits < K):
                only_single = sorted(set(found[row].tolist()) - set(ground_truth[row].tolist()))
                only_batch = sorted(set(ground_truth[row].tolist()) - set(found[row].tolist()))
                candidates = only_single + only_batch
                scores = ads[candidates].astype(np.float64) @ users[row].astype(np.float64)
                boundary_cases.append(
                    {
                        "user_row": int(row),
                        "only_single_query": only_single,
                        "only_batched_ground_truth": only_batch,
                        "differing_candidate_scores_float64": scores.tolist(),
                        "score_spread": float(np.ptp(scores)),
                    }
                )
        print(
            f"{label}: recall={result['recall_at_100']:.6f}, "
            f"mean={result['single_query']['mean_ms']:.3f} ms, "
            f"p99={result['single_query']['p99_ms']:.3f} ms, "
            f"QPS={result['single_query']['qps']:.1f}",
            flush=True,
        )

    passing = [run for run in runs if run["ef_search"] is not None and run["recall_at_100"] >= 0.95]
    if not passing:
        raise RuntimeError("None of the tested HNSW settings met the illustrative 0.95 mean recall")
    selected = passing[0]
    graph.hnsw.efSearch = selected["ef_search"]
    scores, ids = graph.search(users[:1], K)
    candidates = [
        {
            "position": position,
            "ad_row": int(ad_id),
            "ad_id": f"ad-{ad_id:06d}",
            "cosine_similarity": float(score),
            "in_exact_top100": int(ad_id) in set(ground_truth[0].tolist()),
        }
        for position, (score, ad_id) in enumerate(zip(scores[0], ids[0], strict=True), start=1)
    ]
    np.testing.assert_allclose(
        scores[0], ads[ids[0]].astype(np.float64) @ users[0].astype(np.float64), atol=2e-6, rtol=0
    )
    sample_input = {
        "user_id": "user-000000",
        "user_row": 0,
        "dimensions": 64,
        "embedding": users[0].tolist(),
        "k": K,
        "ef_search": selected["ef_search"],
        "note": "Synthetic normalized user embedding; not a trained representation or click label.",
    }
    sample_output = {
        "user_id": sample_input["user_id"],
        "candidate_count": len(candidates),
        "ef_search": selected["ef_search"],
        "exact_top100_overlap": selected["first_user_hits"],
        "score_meaning": "Cosine similarity, not a click probability, bid or auction price.",
        "candidates": candidates,
    }
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "CPU FAISS with synthetic vectors; no trained embeddings or real ad traffic.",
        "environment": {**environment(), "faiss": faiss.__version__, "faiss_threads": THREADS},
        "dataset": {"ads": len(ads), "users": len(users), "dimensions": 64, "seed": 42},
        "config": {
            "k": K,
            "queries": len(users),
            "query_batch": BATCH,
            "warmup_queries": 10,
            "hnsw_neighbors": 32,
            "hnsw_ef_construction": 200,
            "tested_ef_search": list(SEARCH_BUDGETS),
        },
        "data_array_sha256": {
            "ads_float32": hashlib.sha256(ads.tobytes()).hexdigest(),
            "users_float32": hashlib.sha256(users.tobytes()).hexdigest(),
        },
        "source_sha256": {
            str(path.relative_to(WORKSPACE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                WORKSPACE / "src" / "adtech_lab" / "retrieval.py",
                WORKSPACE / "src" / "adtech_lab" / "common.py",
                Path(__file__).resolve(),
            )
        },
        "original_cli_runs": original,
        "controlled_comparison": runs,
        "flat_numerical_boundary_cases": boundary_cases,
        "validation": {
            "same_vectors_in_both_cli_runs": True,
            "saved_indexes_reconstruct_exact_ad_vectors": True,
            "first_three_queries_match_independent_numpy_search": True,
            "reloaded_first_user_matches_cli": True,
            "returned_ids_in_range_and_unique": True,
            "sample_scores_match_float64_dot_products": True,
        },
        "learning_target": {
            "mean_recall_at_100": 0.95,
            "note": "Illustrative mean approximation threshold; not relevance or a production SLO.",
            "selected_ef_search": selected["ef_search"],
        },
        "first_user_candidates": ids[0].tolist(),
        "sample_input": sample_input,
        "sample_output": sample_output,
        "limitations": [
            "The three HNSW settings reuse one saved graph; parallel rebuilding may change it.",
            "The exact reference uses batches of 32; floating-point boundary ties can change IDs.",
            "Each single-query pass evaluates 10,000 users once; no HTTP or concurrent clients.",
            "Batch-32 QPS counts users, not candidates; it is not measured service capacity.",
            "Queries are already normalized and resident; embedding generation is not timed.",
            "Memory and build costs come from separate original CLI processes, not this replay.",
            "Saving arrays and JSON is outside search timing; warmups are excluded.",
            "The final batch contains 16 users, not 32.",
            "Every query requests 100 IDs; no eligibility filtering or business ranking is done.",
        ],
    }
    np.savez_compressed(ROOT / "search-evidence.npz", **arrays)
    write_json(ROOT / "sample-input.json", sample_input)
    write_json(ROOT / "sample-output.json", sample_output)
    write_json(ROOT / "analysis.json", summary)
    print(f"Saved replay evidence. Selected efSearch={selected['ef_search']}.", flush=True)


if __name__ == "__main__":
    main()
