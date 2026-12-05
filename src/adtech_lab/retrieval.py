from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from adtech_lab.common import environment, latency_summary, write_json


def synthetic_embeddings(
    ads: int, users: int, dimensions: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if min(ads, users, dimensions) < 1:
        raise ValueError("Ads, users and dimensions must be positive")
    rng = np.random.default_rng(seed)
    ad_vectors = rng.standard_normal((ads, dimensions), dtype=np.float32)
    ad_vectors /= np.maximum(np.linalg.norm(ad_vectors, axis=1, keepdims=True), 1e-12)
    anchors = ad_vectors[rng.integers(0, ads, users)]
    user_vectors = anchors + 0.2 * rng.standard_normal((users, dimensions), dtype=np.float32)
    user_vectors /= np.maximum(np.linalg.norm(user_vectors, axis=1, keepdims=True), 1e-12)
    return np.ascontiguousarray(ad_vectors), np.ascontiguousarray(user_vectors)


class NumpyIndex:
    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if not 1 <= k <= len(self.vectors):
            raise ValueError("k must be in [1, number of ads]")
        scores = queries @ self.vectors.T
        indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        values = np.take_along_axis(scores, indices, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        return (
            np.take_along_axis(values, order, axis=1),
            np.take_along_axis(indices, order, axis=1),
        )


def recall_at_k(actual: np.ndarray, expected: np.ndarray) -> float:
    if actual.shape != expected.shape or actual.ndim != 2 or actual.shape[1] == 0:
        raise ValueError("Neighbor matrices must have matching nonempty two-dimensional shapes")
    if len(actual) == 0:
        raise ValueError("At least one query is required")
    return float(
        np.mean(
            [
                len(set(found.tolist()) & set(truth.tolist())) / len(truth)
                for found, truth in zip(actual, expected, strict=True)
            ]
        )
    )


def benchmark_retrieval(
    *,
    ads: int = 100_000,
    users: int = 10_000,
    dimensions: int = 64,
    k: int = 100,
    queries: int = 200,
    backend: str = "faiss",
    index_kind: str = "hnsw",
    ef_search: int = 128,
    neighbors: int = 32,
    query_batch: int = 32,
    threads: int = 4,
    seed: int = 42,
    output_dir: str | Path | None = None,
    vectors: tuple[np.ndarray, np.ndarray] | None = None,
    embedding_source: str | None = None,
) -> dict:
    if not 1 <= k <= ads or not 1 <= queries <= users:
        raise ValueError("Require 1 <= k <= ads and 1 <= queries <= users")
    if min(ef_search, neighbors, query_batch, threads) < 1:
        raise ValueError("Index, batch and thread settings must be positive")
    if backend not in {"faiss", "numpy"} or index_kind not in {"flat", "hnsw"}:
        raise ValueError("Unsupported retrieval backend/index")
    if backend == "numpy" and index_kind != "flat":
        raise ValueError("The NumPy backend supports only --index flat (exhaustive search)")
    before_rss = environment()["process_rss_bytes"]
    if vectors is None:
        if embedding_source is not None:
            raise ValueError("An embedding source description requires supplied vectors")
        ad_vectors, user_vectors = synthetic_embeddings(ads, users, dimensions, seed)
        embedding_source = "synthetic normalized vectors, not learned embeddings"
    else:
        ad_vectors, user_vectors = (
            np.ascontiguousarray(value, dtype=np.float32) for value in vectors
        )
        for name, values, rows in (("candidate", ad_vectors, ads), ("query", user_vectors, users)):
            if (
                dimensions < 1
                or values.shape != (rows, dimensions)
                or not np.isfinite(values).all()
                or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5)
            ):
                raise ValueError(
                    f"Supplied {name} vectors must have the declared shape and unit norm"
                )
        embedding_source = embedding_source or "externally supplied normalized vectors"
    evaluation = user_vectors[:queries]
    serialized_bytes = None
    if backend == "faiss":
        import faiss

        faiss.omp_set_num_threads(threads)
        started = time.perf_counter()
        if index_kind == "flat":
            index = faiss.IndexFlatIP(dimensions)
        else:
            index = faiss.IndexHNSWFlat(dimensions, neighbors, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = ef_search
        index.add(ad_vectors)
        build_seconds = time.perf_counter() - started
        serialized_bytes = int(faiss.serialize_index(index).nbytes)
        truth_index = faiss.IndexFlatIP(dimensions)
        truth_index.add(ad_vectors)
        exact_ids = np.concatenate(
            [
                truth_index.search(evaluation[offset : offset + query_batch], k)[1]
                for offset in range(0, queries, query_batch)
            ]
        )
        del truth_index
        version = faiss.__version__
    else:
        started = time.perf_counter()
        index = NumpyIndex(ad_vectors)
        build_seconds = time.perf_counter() - started
        exact_ids = np.concatenate(
            [
                index.search(evaluation[offset : offset + query_batch], k)[1]
                for offset in range(0, queries, query_batch)
            ]
        )
        version = np.__version__
    for query in evaluation[: min(10, queries)]:
        index.search(query[None, :], k)
    seconds = []
    approximate_ids = []
    started = time.perf_counter()
    for query in evaluation:
        before = time.perf_counter()
        _, found = index.search(query[None, :], k)
        seconds.append(time.perf_counter() - before)
        approximate_ids.append(found[0])
    elapsed = time.perf_counter() - started
    batch_seconds = []
    started = time.perf_counter()
    for offset in range(0, queries, query_batch):
        before = time.perf_counter()
        index.search(evaluation[offset : offset + query_batch], k)
        batch_seconds.append(time.perf_counter() - before)
    batch_elapsed = time.perf_counter() - started
    after_rss = environment()["process_rss_bytes"]
    result = {
        "environment": environment(),
        "backend": backend,
        "backend_version": version,
        "index": index_kind,
        "faiss_threads": threads if backend == "faiss" else None,
        "numpy_thread_note": "NumPy BLAS threads are controlled externally, not by --threads",
        "dataset": {"ads": ads, "users": users, "dimensions": dimensions, "seed": seed},
        "embedding_source": embedding_source,
        "evaluated_queries": queries,
        "k": k,
        "hnsw": {"ef_search": ef_search, "neighbors": neighbors} if index_kind == "hnsw" else None,
        "recall_at_k": recall_at_k(np.asarray(approximate_ids), exact_ids),
        "recall_definition": "set overlap with exhaustive cosine neighbors for evaluated users",
        "index_build_seconds": build_seconds,
        "single_query": {**latency_summary(seconds), "qps": queries / elapsed},
        "batched_queries": {
            "batch_size": query_batch,
            "batch_latency": latency_summary(batch_seconds),
            "qps": queries / batch_elapsed,
        },
        "memory": {
            "ad_embedding_bytes": ad_vectors.nbytes,
            "user_embedding_bytes": user_vectors.nbytes,
            "serialized_index_bytes": serialized_bytes,
            "process_rss_bytes": after_rss,
            "process_rss_delta_bytes": (
                after_rss - before_rss if after_rss is not None and before_rss is not None else None
            ),
            "process_rss_status": environment()["process_rss_status"],
            "note": "RSS includes scratch; serialized size is not resident index RAM",
        },
        "first_user_candidates": [int(value) for value in approximate_ids[0]],
    }
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        np.save(output / "ads.npy", ad_vectors)
        np.save(output / "users.npy", user_vectors)
        if backend == "faiss":
            faiss.write_index(index, str(output / "ads.faiss"))
        write_json(output / "retrieval.json", result)
    return result
