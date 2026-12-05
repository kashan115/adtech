# ADTech Labs

**An evidence-backed reference project for advertising machine learning, GPU inference, and serving reliability.**

## Executive overview

ADTech Labs examines the technical components of an advertising decision system across eight reproducible, local-first labs. The project connects click-through-rate prediction, candidate retrieval, ranking, auction logic, model serving, event feedback, worker resilience, and capacity planning.

The implementation combines Python source code, documented experiments, offline walkthroughs, and recorded inputs and outputs. CPU and NVIDIA GeForce RTX 4090 measurements support an explicit evaluation of where GPU acceleration helps, where CPU execution remains competitive, and how serving behavior changes under load or worker failure.

**Project status:** local experiments and supporting evidence are available. This is an educational and experimental reference implementation, not a production advertising platform, a deployed cloud service, or evidence of commercial performance.

## Review guide

| Review objective | Recommended material |
| --- | --- |
| Understand the complete project | [Eight-lab technical narrative](blog/gpu-ad-platform.md) |
| Review the current CPU/CUDA evidence | [Experiment report](recordings/rtx4090-20261204/README.md), [manifest](recordings/rtx4090-20261204/manifest.json), and [training comparison](recordings/rtx4090-20261204/training-comparison.csv) |
| Examine the implementation | [Python package](src/adtech_lab) and [automated tests](tests) |
| Reproduce the GPU experiments | [Environment and execution guide](blog/gpu-ad-platform.md#1-prepare-the-windows-gpu-environment) and [PowerShell runner](scripts/run_gpu_labs.ps1) |
| Follow the historical CPU experiments | [Local reproduction guide](labs/REAL-DATA-LOCAL.md) |

GitHub displays HTML files as source. Download or clone the repository, then open the HTML guides locally to use their navigation, diagrams, and interactive exercises.

## Scope and capabilities

| Lab | Technical scope | Primary guide |
| --- | --- | --- |
| 1. CTR prediction | Criteo data preparation; logistic, MLP, and DLRM-style models; CPU/CUDA training and evaluation | [CTR prediction](labs/01-ctr/README.md) |
| 2. Candidate retrieval | Exact and approximate nearest-neighbor search; FAISS; recall and latency measurement | [Candidate retrieval](labs/02-retrieval/README.md) |
| 3. Ranking | Candidate scoring with click probability, simulated commercial inputs, and explicit value units | [Ranking](labs/03-ranking/README.md) |
| 4. Auctions | Eligibility, quality adjustments, pricing, and explicit no-fill outcomes | [Auctions](labs/04-auction/README.md) |
| 5. Model serving | PyTorch and ONNX Runtime inference; local HTTP serving; latency and load analysis | [Model serving](labs/05-serving/README.md) |
| 6. Event feedback | Durable SQLite event processing, replay, deduplication, and feature updates | [Feedback](labs/06-feedback/README.md) |
| 7. Serving reliability | Same-host workers, queue behavior, slow or terminated processes, and circuit-breaker experiments | [Distributed serving](labs/07-distributed/README.md) |
| 8. Capacity and architecture | Azure service mapping, resilience assumptions, and illustrative capacity/cost calculations | [Architecture and capacity](labs/08-azure/README.md) |

The labs form a connected learning sequence, not a fully integrated live advertising request path. HTTP benchmarks serve the prediction model directly; they do not execute retrieval, auctions, and feedback lookup on every request.

## Selected findings

The current published evidence is identified as **`rtx4090-20261204`**. The training experiment uses 100,000 Criteo impression rows, with 80,000 training rows and 20,000 held-out rows. The comparison below is taken from the [recorded training results](recordings/rtx4090-20261204/training-comparison.csv).

| Model | CPU training | RTX 4090 training | CPU holdout AUC | CUDA holdout AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 2.70 s | 2.18 s | 0.7708 | 0.7708 |
| MLP | 7.39 s | 2.15 s | 0.7345 | 0.7344 |
| DLRM-style | 8.11 s | 2.48 s | 0.7108 | 0.7147 |

These are recorded, workload-specific observations, not production capacity commitments or confidence intervals. CPU and CUDA training produce separately trained checkpoints. The serving comparisons instead reuse identical CPU-trained weights to isolate inference placement.

### Inference: small requests versus larger resident batches

The latest [inference sweep](recordings/rtx4090-20261204/inference-sweep/outputs.json) compares all three models at batches 1, 8, 32, 64, 256, 1,024, and 4,096. Selected endpoints are shown below; the technical narrative contains all 21 CPU/CUDA comparisons.

| Model | Batch | CPU p50 | CUDA p50 | CUDA / CPU examples per second |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 1 | 0.1793 ms | 0.4929 ms | 0.35x |
| Logistic | 4,096 | 0.4121 ms | 0.6390 ms | 0.65x |
| MLP | 1 | 0.1975 ms | 0.3856 ms | 0.50x |
| MLP | 4,096 | 2.7246 ms | 0.4490 ms | 5.90x |
| DLRM-style | 1 | 0.2347 ms | 0.5134 ms | 0.43x |
| DLRM-style | 4,096 | 4.2903 ms | 0.6202 ms | 6.83x |

This is float32 model-forward work on resident tensors, excluding input transfer, raw-feature preparation, network handling, and queues. Values summarize three short trials. The throughput ratio is calculated from median trial examples/second, not from the ratio of p50 latencies. The first tested batch with a CUDA throughput advantage was 1,024 for the MLP and DLRM-style models; logistic did not show an advantage at any tested batch.

### HTTP load and reliability

The same publication includes **12 MLP HTTP load points**, covering both devices, batches 1/64, and offered rates of 40/160/640 requests per second. These are separate six-second trials with one worker and a 100 ms timely-response threshold.

| Device | HTTP batch | Offered requests/s | Offered requests completed within 100 ms | Successful-response p99 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 1 | 640 | 100.0% | 4.32 ms |
| CUDA | 1 | 640 | 25.5% | 875.51 ms |
| CPU | 64 | 640 | 4.5% | 1,201.62 ms |
| CUDA | 64 | 640 | 4.2% | 1,352.76 ms |

All tested 40/160 requests-per-second points completed within 100 ms in this short run. The higher offered load demonstrates why resident GPU throughput must not be presented as end-to-end HTTP capacity. The HTTP contract caps request batches at 64; batch 4,096 is a resident benchmark only.

Separate logistic-model worker experiments cover eight scenarios on each device. With a terminated worker, a circuit breaker increased the timely fraction from 70.0% to 94.3% on CPU and from 70.0% to 94.4% on CUDA. These are same-host observations; the CUDA workers share one physical GPU. Full failure counts, timely goodput, and successful-only p99 appear in the [technical report](blog/gpu-ad-platform.md).

The findings support three practical conclusions:

- **Acceleration depends on workload.** CUDA reduced MLP and DLRM-style training time in this run, but small-batch inference did not automatically become faster on the GPU. Resident inference, data transfer, and HTTP serving have different measurement boundaries.
- **Model complexity is not a guarantee of better predictive quality.** The logistic baseline achieved the strongest held-out AUC in this untuned experiment. The results do not establish that it is the best model for other datasets or production objectives.
- **Reliability must be measured alongside throughput.** The worker experiments include overload, slow workers, and actual process termination. Successful-only latency can conceal failed or late requests; the reports distinguish request throughput from timely successful work.

Full inputs, outputs, hardware metadata, and published evidence checksums are linked from the [experiment manifest](recordings/rtx4090-20261204/manifest.json). Historical recordings remain separate and must not be interpreted as fresh measurements on another machine.

The [historical CPU source archive](recordings/cpu-20261012-source.zip) contains only the 12 Python source files needed to verify the older CPU recording against its published hashes. It is provenance evidence, not the current implementation; the tests do not require the removed Git history.

## Evidence boundaries and responsible use

| Category | What the repository establishes |
| --- | --- |
| Observed data | Criteo feature rows and historical binary click labels; the bounded prefix is not a random population sample |
| Local execution | CPU/CUDA model training, FAISS CPU retrieval, PyTorch/ONNX Runtime inference, local HTTP load, SQLite replay, and worker-failure experiments |
| Simulated inputs | Candidate/user identities, bids, quality, frequency state, and conditional conversion probabilities in the real-data track |
| Planning assumptions | Replica scaling, resilience reserves, and illustrative USD rates; not a current cloud quotation |
| Not executed in the recorded GPU run | TensorRT, Triton, a Kafka broker, Azure operations, or multi-node deployment |
| Not demonstrated | Live advertising traffic, causal business lift, production calibration, commercial readiness, or fleet-scale performance |

Criteo provides click labels, not conversion labels. Historical clicks were not caused by the simulated auction. Two CUDA workers on this host share one physical GPU and do not demonstrate multi-GPU or multi-node scaling.

Services bind to loopback by default and do not include production authentication. Do not expose them publicly. Load only locally trusted model checkpoints.

### Data attribution and publication scope

Criteo's Display Advertising Challenge data and the attributed, data-derived examples are subject to the original [Criteo release terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Review those restrictions before downloading, adapting, or considering commercial use. Repository access does not remove third-party data restrictions.

The real-data evidence publishes scoped inputs and outputs, aggregate results, provenance, and three attributed held-out feature examples. Raw Criteo rows, real-data-trained weights, full prediction CSVs, complete serving fixtures, real-data vector indexes, and feedback databases are not included.

Selected **synthetic** artifacts are versioned for reproducibility, including vectors, indexes, checkpoints, and reports. These make the download larger than a source-only repository. Virtual environments, local datasets, credentials, and newly generated experiment outputs are excluded. Presentation materials and the former interactive handbook are excluded from the published project snapshot and its main-branch history.

## Getting started

### 1. Download and review

```powershell
git clone --branch main https://github.com/kashan115/adtech.git
Set-Location .\adtech
Start-Process .\blog\gpu-ad-platform.html
```

The HTML guides work offline after download; external reference links require internet access. Replace historical absolute paths in recorded walkthroughs with your checkout path.

### 2. Run the lightweight local demo

Use Python 3.11 or 3.12. This path does not require a GPU, Docker, an Azure subscription, or an advertising-data download.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m adtech_lab demo
.\.venv\Scripts\python.exe -m pytest
```

The demo uses small synthetic inputs and analytical toy probabilities, not trained models. Generated outputs are written under `artifacts`.

The core/dev installation was verified in a fresh virtual environment: the demo runs, `pip check` reports no broken requirements, and the test suite passes without optional ML/GPU packages. Tests requiring those packages skip explicitly.

### 3. Reproduce the CPU/CUDA experiments

Follow the [tested Windows GPU environment](blog/gpu-ad-platform.md#1-prepare-the-windows-gpu-environment), confirm CUDA executes successfully, and review the data terms before running:

```powershell
.\scripts\run_gpu_labs.ps1 -InferenceSweep
```

The runner downloads a bounded Criteo sample, trains on CPU and CUDA, executes the local experiments, and publishes scoped evidence for a new run. The inference sweep includes three-model resident batches up to 4,096 and a bounded MLP HTTP load sweep. It does not provision cloud resources.

To keep a reproducible name and rebuild the technical report from your own evidence:

```powershell
$run = "rtx4090-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\scripts\run_gpu_labs.ps1 -RunId $run -InferenceSweep
.\.venv\Scripts\python.exe .\scripts\build_gpu_blog.py --evidence ".\recordings\$run"
```

Choose either this named-run sequence or the single runner command above, not both. The article builder verifies the published evidence hashes before rebuilding the Markdown and HTML narrative. That intentionally replaces the local narrative with your run; keep the versioned report if you want to compare with the original measurements.

Do not install the `export` and `export-gpu` extras together: they select different ONNX Runtime distributions that share the same import namespace. Use the documented versions and a separate output directory for each experiment.

## Repository structure

```text
src\adtech_lab\    Shared models, data processing, serving, and experiment logic
labs\             Eight lab guides and historical reproduction instructions
tests\            Unit, integration, and recorded-evidence checks
scripts\          GPU experiment runner, evidence publisher, and article builder
recordings\       Scoped CPU/CUDA evidence and experiment manifests
blog\             Technical narrative, offline HTML, and workflow diagrams
artifacts\        Selected historical synthetic artifacts; new outputs are ignored
deploy\           Optional local container assets
```

Optional dependency groups separate ML, retrieval, serving, export, Kafka, metrics, and documentation tooling. Install only the dependencies required for the selected lab. FAISS availability varies by platform; consult the lab guides before choosing a runtime.

## Publication validation

| Check | Result |
| --- | --- |
| Fresh core/dev installation | 152 tests passed; 11 optional/data-dependent checks skipped; demo and dependency checks passed |
| Prepared CPU/CUDA environment | 199 tests passed; one raw-data-dependent check skipped |
| GPU report regeneration | Markdown, offline HTML, and evidence metadata reproduced byte-for-byte from the latest published evidence |
| Result consistency | Six training results, 21 resident CPU/CUDA pairs, 12 HTTP points, and 16 worker scenarios checked against their recorded JSON/CSV |
| Documentation navigation | 236 local links checked across the README, experiment report, reproduction guide, and walkthroughs |
| Code quality | Configured Ruff lint passed; updated test files passed formatting checks |

These are publication-time validation results on the tested Windows environments, not a guarantee of identical timings or compatibility with every dependency version and host. The full environment emitted upstream FastAPI/Starlette and legacy ONNX exporter deprecation warnings. Raw-data tests require locally regenerated Criteo inputs and weights.

## Measurement principles

All results should be interpreted within their recorded hardware, software, dataset, and load conditions. Model microbenchmarks exclude work such as feature lookup, transfer, network handling, and queues unless explicitly stated. HTTP results include a different execution boundary.

Requests per second and examples per second are not interchangeable. Retrieval recall measures agreement with exact nearest neighbors, not advertising relevance or business lift. Short local runs establish experimental behavior, not reliable production p99 or deployment capacity. Production conclusions require representative traffic, sustained trials, confidence estimates, security controls, and independently validated operational assumptions.
