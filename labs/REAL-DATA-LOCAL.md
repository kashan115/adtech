# Real Criteo: eight local labs

This is the **real-data / explicit-simulation track**, separate from the original
synthetic recordings. Read the [HTML walkthrough](../real-data-labs-walkthrough.html)
for inputs, outputs, diagrams and recorded results; use the
[experiment report](../recordings/rtx4090-20261204/README.md)
for the current CPU/CUDA findings and their interpretation.

**Local execution only. No Azure login, API call, deployment or resource creation.**
This guide preserves the historical CPU-only recording. The separate
[completed CPU/RTX 4090 report](../recordings/rtx4090-20261204/README.md) now includes
all eight labs, larger-batch inference and bounded HTTP load comparisons.
The older CPU results below have not been relabeled as GPU results.

## What is real, and what is not

| Component | Actual input | Important boundary |
|---|---|---|
| Lab 1 | 100,000 Criteo impression rows and binary click labels | First 80,000 train; final 20,000 holdout; not the full dataset |
| Lab 2 | 64-D hidden representations from the Criteo-trained MLP | Row proxies, not identified real ads; 10,000 simulated queries |
| Lab 3 | Exact 100 retrieved feature rows, real-trained logistic CTR | CPC bids, quality and conditional CVR are simulated |
| Lab 4 | Unchanged ranked candidates and simulated eligibility | A configurable toy auction, not OpenRTB or payment settlement |
| Lab 5 | Same logistic checkpoint and held-out rows 80,001-80,064 | CPU PyTorch/ONNX and loopback HTTP; no TensorRT/Triton execution |
| Lab 6 | All 20,000 holdout labels: 4,705 clicks, no conversions | Generated IDs/timestamps; historical labels, not auction-caused clicks |
| Lab 7 | Same checkpoint and fixed held-out batch-1 record | Multiple processes on one host, not a multi-node cluster |
| Lab 8 | Observed timely goodput and sample click rate | Local arithmetic; scaling, GPU throughput and prices are assumptions |

The MLP was not trained as a user/ad two-tower. Its penultimate 64-dimensional
hidden layer supplies a convenient learned representation; rows are normalized
before indexing. Query proxies select row anchors and add seeded Gaussian noise.
The catalog includes training and holdout rows, so downstream ranking is not a
new held-out quality evaluation. Recall@100 measures agreement with exact vector
search, not relevance or clicks. HNSW-128 and HNSW-256 are **independently built
graphs**, not an isolated same-graph efSearch experiment.

The logistic model was chosen after observing this experiment's holdout result.
That is useful for a teaching pipeline, not a new independent production test.
Criteo sampled click/non-click classes differently: neither the sample click
rate nor the model probabilities establish live-traffic calibration. Simulated
auction eCPMs are consequently mechanics examples, not revenue estimates.

## Environment

Use Python 3.11 or 3.12 and an isolated virtual environment. The original project
setup selects the CPU PyTorch wheel, then resolves its dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-deps "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[ml,retrieval,serve,export,dev]"
.\.venv\Scripts\python.exe -m pip check
```

Do not reinstall these packages just to replay on the already prepared office
environment. The optional FAISS wheel must exist for your Python/platform.
The connected runner deliberately uses FAISS; it does not quietly substitute a
different backend. No Docker, Kafka broker, Azure CLI or cloud subscription is
needed for this track.

## Fresh-checkout reproduction

Review [Criteo's release terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/)
first. The data and data-derived examples/adaptations use
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not the
mirror's conflicting CC0 metadata. Attribute Criteo, preserve noncommercial and
share-alike terms, and do not treat this lab as production-use permission.

Run from the repository root in PowerShell:

```powershell
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$data = ".\data\criteo-$stamp"
$training = ".\artifacts\real-training-$stamp"
$cohort = ".\artifacts\real-hybrid-$stamp"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"

# Explicit opt-in download; never an automatic fallback from synthetic examples.
.\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment download --rows 100000 --output $data

# Three CPU models, train-only preprocessing, row-order holdout and source receipts.
.\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment run --data $data --output $training --buckets 4096 --embedding-dim 16 --epochs 5 --batch-size 512 --threads 4 --iterations 1000 --warmup 100 --seed 42

# Retrieval, ranking, auction, serving, feedback, worker failures, local worksheet.
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $cohort --stage all --device cpu
```

The downloader streams past the archive's unlabeled test member. This recording
transferred about 516 MiB to retain a 23.20 MiB training prefix; the transfer cap
is 1 GiB. The receipt hashes identify the saved prefix and received bytes.
**The full archive MD5 and final gzip CRC are not checked for a partial download.**
No raw dataset or trained real-data checkpoint is supplied in GitHub.

On the original office machine, reuse the already verified training instead:

```powershell
$data = ".\data\criteo-kaggle-100k-20261012"
$training = ".\artifacts\lab1-real-criteo-cpu-20261012"
$cohort = ".\artifacts\real-hybrid-repeat-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $cohort --stage all --device cpu
```

Every new cohort must use a fresh output directory. The runner verifies dataset,
checkpoint and request-fixture hashes. It will not silently use synthetic data,
fall back from an unavailable CUDA device, or overwrite a frozen recording.

For staged execution, run these in order with the same paths:

```powershell
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $cohort --stage prepare
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $cohort --stage serve --device cpu
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $cohort --stage distribute --device cpu
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $cohort --stage design
```

`prepare` includes Labs 2, 3, 4 and 6. `serve` is Lab 5, `distribute` is Lab 7,
and `design` is Lab 8. The last stage writes the combined `analysis.json`.
Failed stages can leave partial evidence: inspect it, preserve it under an
explicitly named failed-run folder if needed, and use fresh outputs for a rerun.
Do not overwrite the published recording to obtain more favorable numbers.

## Measurement and process boundaries

Lab 5 runs four batches at 40 offered HTTP requests/s for ten seconds each.
Resident-model comparisons include the probability sigmoid but exclude
preprocessing, JSON, queues and network. Original Lab 1 timing excludes the
sigmoid. ONNX Runtime remains CPU-only even for a later CUDA PyTorch replay.
Fixed payload reuse does not model diverse production traffic or batch-fill wait.

Lab 7 has eight 15-second scenarios. Healthy runs offer 80 requests/s; overload
runs offer 600. The slow-worker delay is 200 ms; the killed worker is terminated
at approximately second 6. Queue capacity is 32, client concurrency 64, HTTP
timeout/server deadline 500 ms, and the on-time target 100 ms for 99% of offered
requests. Reports include offered outcomes and timely goodput, not merely
successful-response p99. Queue metrics are sampled, not exact continuous peaks.
These short, single trials do not certify capacity or statistical superiority.

Services bind only to `127.0.0.1`, starting at ports 18380/18381. If those ports
are occupied, choose a free pair with `--base-port`; do not stop somebody else's
process. Readiness checks verify the responding PID is owned. The helper
terminates only its own process trees and records cleanup after each scenario.
The unauthenticated learning service must not be exposed publicly.

Feedback uses SQLite, not Kafka. Reversed delivery exercises click-before-
impression reconciliation; duplicate append and a second consumer must not
increment counters again. Its online features are not wired into the static
CTR model. A future retraining path needs point-in-time features, mature labels,
fresh evaluation, a versioned registry and a controlled rollout.

## Historical handoff: RTX 4090

The handoff below describes the original plan. It has since been executed in
the [GPU reproduction guide](GPU-LOCAL.md); use that guide's tested
environment and runner for a fresh comparison.

On the GPU machine, install a **CUDA-enabled PyTorch build** using the
[official selector](https://pytorch.org/get-started/locally/), in a separate
environment rather than replacing the recorded CPU environment. Then install
the project's extras and verify:

```powershell
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__); print(torch.cuda.get_device_name(0))"
```

Copy the locally retained dataset/source receipt and trusted CPU training
directory, or reproduce them using the earlier commands. They are not in GitHub.
Use the same data and preprocessing configuration for a separate comparison:

```powershell
$comparison = ".\artifacts\criteo-cpu-cuda-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\.venv\Scripts\python.exe -m adtech_lab train --criteo "$data\train.txt" --rows 100000 --target ctr --models logistic mlp dlrm --devices cpu cuda --buckets 4096 --embedding-dim 16 --epochs 5 --batch-size 512 --threads 4 --iterations 1000 --warmup 100 --seed 42 --output $comparison
```

This command creates new CPU/CUDA checkpoints and a `comparison.json`; it is
separate from the provenance-enriched CPU training directory consumed by the
connected runner. Do not substitute that directory without the expected
`analysis.json`, source receipt and checkpoint hashes.

To compare inference placement using the **same existing CPU-trained weights**:

```powershell
$gpuCohort = ".\artifacts\real-hybrid-cuda-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training $training --output $gpuCohort --stage all --device cuda
```

Preparation/FAISS and ONNX timing remain CPU. PyTorch serving and worker tests
use CUDA. Two worker processes share the same default GPU; they are not two
GPUs or two GPU nodes. Do not convert worker-count arithmetic into a GPU fleet
recommendation. A small logistic model may be faster economically on CPU: measure
end-to-end latency and useful throughput rather than promising a GPU speedup.
TensorRT engines and Triton serving require separate target-hardware steps from
[Lab 5](05-serving/README.md); neither is executed by this replay.

## Evidence and publication

The frozen CPU cohorts are:

- `artifacts\lab1-real-criteo-cpu-20261012`: real training, provenance and examples.
- `artifacts\real-data-hybrid-20261012`: connected phase reports and lineage.

Published JSON contains aggregate results, selected examples, scoped candidate
outputs, per-scenario metrics, code/checkpoint hashes and cleanup receipts.
Raw training rows, complete prediction CSVs, real-trained `.pt` files, the full
64-row serving fixture, vectors, indexes, generated model binaries, databases and
worker logs remain local. The three attributed Lab 1 examples are intentional
limited data-derived examples, not the complete dataset.

Keep original recordings immutable. A fresh machine produces its own timings,
HNSW graphs and learned weights; compare configurations and results, not an
expectation of identical runtime numbers or cross-platform training hashes.
