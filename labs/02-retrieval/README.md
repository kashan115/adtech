# Lab 2: candidate retrieval

**Current real-data track:** [learned row representations and FAISS results](../../real-data-labs-walkthrough.html#lab2).
The Criteo-trained MLP produces normalized 64-D representations of 100,000 real
feature rows. The 10,000 query proxies are simulated, not identified users.
Flat and two separately built HNSW indexes retrieve 100 candidates; exact
retrieved row identities continue into ranking. This is index fidelity, not
real-ad relevance. [Local rerun commands](../REAL-DATA-LOCAL.md).

**Goal:** create **100,000 ads and 10,000 users**, generate 64-dimensional
normalized embeddings, and retrieve candidates with FAISS.

## Start with the completed CPU workshop

Open [lab2-cpu-walkthrough.html](../../lab2-cpu-walkthrough.html) for a step-by-step
lesson with actual input/output samples and measured results. The office
environment has CPU FAISS 1.15.1 installed alongside NumPy 1.26.3; the CPU Lab 1
environment was preserved. No GPU, CUDA, Docker, real ads, or user data is needed.

The recorded experiment generated the full population and evaluated **all 10,000
users**, with 64-dimensional float32 vectors, K=100, four permitted FAISS threads,
and query batches of 32. A controlled replay reused the same HNSW graph:

| Index / efSearch | Mean Recall@100 | Mean single-query ms | Observed p99 ms | Serial QPS |
| --- | ---: | ---: | ---: | ---: |
| FlatIP | 0.999999 | 1.293 | 2.115 | 771 |
| HNSW / 128 | 0.804101 | 0.569 | 0.882 | 1,748 |
| HNSW / 512 | 0.990628 | 2.139 | 2.884 | 466 |
| HNSW / 1024 | 0.999511 | 4.642 | 5.687 | 215 |

These are synthetic-index fidelity and local search measurements, not click
relevance or HTTP capacity. At high recall, HNSW was slower and had a larger
serialized index than FlatIP on this dataset. FlatIP's one differing neighbor
slot arose from single-query versus batched floating-point accumulation at a
near-tied cutoff; the numerical evidence is saved, not rounded away.

Artifacts are in `artifacts\lab2-cpu-office-20261009`: `flat` and `hnsw` preserve
the original CLI runs; `analysis.json` contains the controlled comparison;
`sample-input.json` and `sample-output.json` contain a complete 64-coordinate
query and its 100 candidates. `search-evidence.npz` retains returned IDs, exact
IDs, hit counts, and raw timings. The captured `analyze_saved_indexes.py` can replay
these saved indexes without rebuilding the graph; keep it beside its input folders.

The sample output uses efSearch 512, the smallest **tested** HNSW budget passing an
illustrative 95% mean recall threshold. This is not a production recommendation or
a per-user guarantee: 11 users had fewer than 95 exact hits. The original HNSW
index file still stores efSearch 128; the sample command explicitly changes the
loaded copy. The analysis report's `first_user_candidates` is the 512-budget
shortlist available for a later Lab 3 run.

### 200-query CPU runs (2026-10-09)

Three additional CLI runs generated 100,000 synthetic ads and 10,000 users with
64-dimensional vectors (seed 42), then evaluated the first 200 users at K=100
with four FAISS threads. Unlike the controlled replay above, the two HNSW
commands independently built their graphs; their timing comparison is
illustrative, not an isolated efSearch experiment.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m adtech_lab retrieve --ads 100000 --users 10000 --k 100 --queries 200 --index hnsw --ef-search 128 --threads 4 --output .\artifacts\lab2-cpu-hnsw-200
.\.venv\Scripts\python.exe -m adtech_lab retrieve --ads 100000 --users 10000 --k 100 --queries 200 --index flat --threads 4 --output .\artifacts\lab2-cpu-flat-200
.\.venv\Scripts\python.exe -m adtech_lab retrieve --ads 100000 --users 10000 --k 100 --queries 200 --index hnsw --ef-search 512 --threads 4 --output .\artifacts\lab2-cpu-hnsw-512-200
```

| Run and report | Mean recall@100 | Mean single-query ms | Observed p99 ms | Serial QPS | Serialized index |
| --- | ---: | ---: | ---: | ---: | ---: |
| [HNSW / 128](../../artifacts/lab2-cpu-hnsw-200/retrieval.json) | 0.80315 | 0.641 | 1.045 | 1,556 | 52.8 MB |
| [FlatIP](../../artifacts/lab2-cpu-flat-200/retrieval.json) | 1.00000 | 1.841 | 2.267 | 542 | 25.6 MB |
| [HNSW / 512](../../artifacts/lab2-cpu-hnsw-512-200/retrieval.json) | 0.99095 | 1.997 | 3.153 | 500 | 52.8 MB |

Each output directory contains `ads.npy`, `users.npy`, `ads.faiss`, and
`retrieval.json`. Both vector arrays have the expected 100,000x64 and 10,000x64
shapes, each saved index reloads with 100,000 vectors, and each report includes
100 first-user candidates for Lab 3. FlatIP is slightly faster than HNSW / 512
here, despite HNSW / 128 being faster at lower recall. These are local synthetic
search results, not trained-embedding relevance or HTTP capacity. Keep these
directories intact and use new output paths for repeat runs.

## Run your own experiment

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[retrieval]"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\adlab.exe retrieve --ads 100000 --users 10000 --k 100 --queries 200 --index hnsw --ef-search 128 --threads 4 --output .\artifacts\retrieval
.\.venv\Scripts\adlab.exe retrieve --ads 100000 --users 10000 --k 100 --queries 200 --index flat --threads 4 --output .\artifacts\retrieval-flat
```

The default creates the full population but benchmarks the first **200** users.
Use `--queries 10000` to evaluate every user; exhaustive ground truth will cost
substantially more. Ground truth and search run in bounded query batches rather
than constructing a 10K-by-100K similarity matrix.

If FAISS has no wheel for your platform, use WSL2/Linux, or try the explicitly
labeled **NumPy exact baseline**:

```powershell
.\.venv\Scripts\adlab.exe retrieve --backend numpy --index flat --ads 2000 --users 100 --queries 20 --k 100 --output .\artifacts\retrieval-small
```

## Artifacts and interpretation

`ads.npy`, `users.npy`, `ads.faiss` (FAISS only), and `retrieval.json` are persisted
in the output directory. Synthetic user vectors are perturbed ad-vector anchors;
they are not trained user/ad embeddings. Inner product equals cosine similarity
after normalization.

FAISS FlatIP is the exact reference; HNSW is approximate. Recall@K is
`mean(|approx_top_k intersect exact_top_k| / K)`. It measures index approximation,
not relevance or business outcomes. The report includes the first user's
candidate IDs so Lab 3 can consume them.

Both single-query latency percentiles/QPS and batched-query throughput are
reported. These are serial local search calls, not HTTP capacity. Memory includes
raw embedding sizes, serialized index bytes, absolute process RSS, and its delta.
The RSS delta includes generation and exact-reference scratch/allocator retention;
it is **not** index-only memory or a peak-memory measurement.

## Exercises

1. Sweep `--ef-search 32`, `128`, `512` and `--neighbors 16`, `32`. Plot recall,
   p99, QPS, index build time, and serialized size against each other.
   Reload one saved HNSW graph when isolating efSearch; parallel rebuilding can
   change graph structure. Changing neighbors requires a different graph.
2. Verify flat recall is 1.0 (apart from equivalent-score tie choices), then
   choose and justify your own ANN quality threshold, such as recall >= 0.95.
3. Expand to one million ads and explain why scoring all ads with the expensive
   ranker makes per-opportunity work, bandwidth, and deadlines unacceptable.
4. Add a two-tower training objective and held-out relevance labels as an
   extension; do not call random embeddings a trained retrieval system.

Eligibility should reduce the search space before retrieval when possible,
followed by exact checks afterward. This starter demonstrates post-retrieval
eligibility in Lab 4, so filtering can leave fewer than 100 usable ads. Production
systems may need oversampling, partitioned indexes, and refill logic.

Reference: [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes).
