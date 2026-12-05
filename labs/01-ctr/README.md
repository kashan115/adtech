# Lab 1: CTR prediction

**Goal:** compare hashed logistic regression, an embedding MLP, and a DLRM-style
interaction model on the same examples and preprocessing, then compare CPU/CUDA.

## Completed real-data follow-up

The [connected real-data track](../../real-data-labs-walkthrough.html#lab1)
now carries these checkpoints into retrieval, ranking and serving, and the real
holdout click labels into feedback. See the [local rerun guide](../REAL-DATA-LOCAL.md)
for the historical CPU sequence. The
[completed CPU/RTX 4090 comparison](../../recordings/rtx4090-20261204/README.md) includes
fresh three-model training and larger-batch inference. Nothing is deployed to Azure.

Open [Lab 1B: Real Ad Clicks, Real CPU Results](../../lab1-real-criteo-walkthrough.html).
On 2026-10-12 UTC, the three models trained on **80,000 real Criteo impressions**
and were evaluated on **20,000 held-out impressions**. These are the first
100,000 labeled rows of the 2014 Kaggle `dac-v1` training archive, obtained from
a [public Figshare mirror](https://figshare.com/articles/dataset/5732310/1) because
the original download endpoint was unavailable. This is not the separate 1 TB
dataset, a full-dataset benchmark, or an official Kaggle score.

| Model | Holdout ROC AUC | Holdout log loss |
| --- | ---: | ---: |
| Constant training CTR | 0.5000 | 0.5459 |
| Logistic | 0.7708 | 0.4564 |
| MLP | 0.7327 | 0.5045 |
| DLRM-style | 0.7101 | 0.5484 |

The experiment used five epochs, batch 512, 4,096 buckets/field, embedding
width 16, seed 42, and four CPU threads. Normalization and the constant baseline
were fitted on training rows only. The row-order holdout was not used for tuning.
The larger models fit training more closely but generalized worse in this
untuned prefix experiment. No GPU was run.

The guide explains the actual complete input and three outputs, missing values,
new categories, hash collisions, accuracy versus calibration, CPU batches
1/8/32/64, model memory, and what the measurements cannot establish.
The original synthetic walkthrough and its saved results remain distinct.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
$run = ".\artifacts\lab1-real-criteo-repeat-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment run --data .\data\criteo-kaggle-100k-20261012 --output $run
```

For a fresh checkout, download into a new directory first:

```powershell
$data = ".\data\criteo-kaggle-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment download --rows 100000 --output $data
$run = ".\artifacts\criteo-new-machine-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment run --data $data --output $run
```

Review [Criteo's original terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/)
first: **CC BY-NC-SA 4.0**, not the mirror's conflicting CC0 metadata.
The dataset-derived examples and adaptations retain that license, with attribution
and transformations documented in `examples.json`. This is educational use, not
commercial deployment permission. The downloader transferred about 516.1 MiB
because unlabeled `test.txt` precedes `train.txt` in the gzip archive, but kept
only a 23.20 MiB labeled prefix. It caps compressed transfer at 1 GiB, does not
extract archive paths, and records SHA-256 values. **The full archive MD5 and
final gzip CRC were not checked** for this deliberately partial download.

Aggregate results, provenance and three attributed examples are published under
`artifacts\lab1-real-criteo-cpu-20261012`. Raw data, `.pt` checkpoints, and complete
row-level prediction CSVs stay local. The `random_submission.csv` supplied in
the workspace has only `Id,Predicted`; it was not used as training data.
The runner refuses existing output directories and mismatched dataset hashes.

## Start here without a GPU

Open the [CPU-first walkthrough](../../lab1-cpu-walkthrough.html), or run
`Start-Process .\lab1-cpu-walkthrough.html` from the project root. It explains
the environment and every CPU learning step, with the actual office-desktop
results recorded on 2026-10-09.

The local `.venv` now has CPU-only PyTorch and the `ml,dev` dependencies.
Use explicit `.venv\Scripts` paths in new PowerShell terminals; activation and
execution-policy changes are unnecessary. `.vscode\settings.json` sets the
workspace's default Python interpreter to that environment.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
$run = ".\artifacts\lab1-cpu-practice-" + (Get-Date -Format "yyyyMMdd-HHmmss")
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\adlab.exe train --synthetic --rows 4096 --epochs 2 --models logistic mlp dlrm --devices cpu --threads 4 --output $run
```

The recorded experiment used 20,000 synthetic rows, 16,000 training / 4,000
holdout, five epochs, batch 256, 1,024 hash buckets, embedding width 16, seed 42,
and four CPU threads. Each inference batch size had 100 warmups and 1,000 timed
iterations. Both complete runs and their checkpoints are under
`artifacts\lab1-cpu-office-20261009\first` and `repeat`; `analysis.json` in the
parent directory adds a train-fitted constant baseline, final-training metrics,
reloaded-checkpoint checks, example predictions, and reproducibility metadata.

Logistic's holdout AUC/log loss were **0.6674 / 0.4301**, compared with
**0.5936 / 0.5910** for MLP and **0.5790 / 0.6189** for DLRM-style. The neural
models fit the training rows much more closely but generalized worse. This is
a useful overfitting lesson, not evidence that logistic always wins on Criteo.
The constant-CTR baseline had log loss **0.4575** and AUC **0.5**.

For the original 2026-10-09 run, no Criteo file was available and no dataset was
downloaded. These are real CPU
executions on synthetic data, not real-ad accuracy or GPU measurements. The HTML
tables are a static snapshot; use new output directories for your own runs.
The exact CPU dependency snapshot is
`artifacts\lab1-cpu-environment\requirements-cpu.txt`; do not reuse its CPU-only
PyTorch pin unchanged in the later CUDA environment.

### Small CPU smoke run (2026-10-09)

The separate [4,096-row comparison report](../../artifacts/lab1-cpu-synthetic/comparison.json)
records a two-epoch synthetic CTR run (seed 42, batch size 256, four CPU threads,
1,024 hash buckets, embedding width 16). The first 3,276 rows trained each
model; the final 820 rows were held out. This is distinct from the 20,000-row
workshop experiment above.

```powershell
.\.venv\Scripts\python.exe -m adtech_lab train --synthetic --rows 4096 --epochs 2 --models logistic mlp dlrm --devices cpu --output .\artifacts\lab1-cpu-synthetic
```

| Model | Holdout ROC AUC | Holdout log loss | Training examples/s |
| --- | ---: | ---: | ---: |
| Logistic | 0.5826 | 0.5837 | 42,370 |
| MLP | 0.5230 | 0.4672 | 27,340 |
| DLRM-style | 0.5237 | 0.4690 | 22,851 |

The report also contains Brier score, calibration error, and forward timing for
batches 1, 8, 32, and 64. The three `.pt` checkpoints in the same directory
were each reloaded with `Predictor` on CPU. No real Criteo data or GPU was used;
these short-run timings are not steady-state capacity measurements. Use a new
output directory to preserve this report when repeating the command.

## Run

Install `.[ml]` using the CPU or CUDA PyTorch instructions in the root README.
Start with a small, explicitly synthetic workload:

```powershell
adlab train --synthetic --rows 4096 --epochs 2 --models logistic mlp dlrm --devices cpu
```

For real click data, obtain the labeled **Criteo Kaggle training TSV** through the
[official challenge](https://www.kaggle.com/c/criteo-display-ad-challenge/data),
review its terms, extract it yourself, and place `train.txt` under `data`.
The unlabeled Kaggle test file is not accepted.

```powershell
adlab train --criteo .\data\train.txt --rows 100000 --epochs 3 --devices cpu --output .\artifacts\criteo-cpu
adlab train --criteo .\data\train.txt --rows 100000 --epochs 3 --devices cpu cuda --iterations 1000 --output .\artifacts\criteo-cpu-gpu
```

The [Criteo click-log dataset](https://ailab.criteo.com/download-criteo-1tb-click-logs-dataset/)
documents the same labeled 40-column layout: label, 13 numeric features, 26
categorical features. A bounded prefix of a day file is also accepted. Do not
load the full terabyte dataset with this in-memory teaching implementation.
The Kaggle and terabyte datasets differ; record which one you used.

## Implementation and measurements

`data.py` clips negative counts to zero, maps missing counts to zero, applies
`log1p`, and fits normalization on **training rows only**. Each categorical field
has its own deterministic BLAKE2 hash and embedding/weight table. Bucket zero
represents missing values. The checkpoint packages schema, hash version, scale,
weights, task, and data provenance for reuse at serving time.

| Model | Computation |
| --- | --- |
| Logistic | Dense linear term + per-field one-hot-equivalent hashed weights |
| MLP | Concatenated categorical embeddings and dense features -> 128 -> 64 -> logit |
| DLRM-style | Dense bottom MLP, 26 embeddings, 351 pairwise dot products, top MLP |

This is a small DLRM-inspired model, not Meta's complete distributed DLRM stack.
All three output logits and use binary cross-entropy with logits and Adam.
The starter uses the same defaults, not an equally tuned hyperparameter search.

Inspect `comparison.json` and task/model/device-specific `.pt` checkpoints.
Record ROC AUC, log loss, Brier score, 10-bin calibration error, training
examples/sec, parameter bytes, process RSS, and forward latency/throughput for
batches **1, 8, 32, 64**. AUC is explicitly null for single-class holdouts.
Forward timing excludes preprocessing/transfers/network/queues; CUDA calls are
synchronized. Allocated CUDA memory is not reserved memory or total board usage.
Training timing includes per-batch transfers and scalar-loss synchronization.

The final 20% of loaded rows is a holdout, not automatically a temporal holdout.
No timestamps are invented for Kaggle data. For a serious experiment, use
separate time windows, validation for tuning, and an untouched test set. Account
for Criteo's sampling before treating probabilities as production-calibrated CTR.

## Exercises and acceptance criteria

1. Re-run with identical seeds and report variation; record CPU threads, actual
   GPU name, precision, software versions, and whether clocks/power are stable.
2. Increase `--buckets` from 1024 to 16384. Measure collision/quality changes and
   embedding memory; one FP32 embedding table costs `rows * dimension * 4` bytes,
   before optimizer state, replicas, or allocator overhead.
3. Compare batch-1 latency with batch-64 throughput. Explain why dense compute
   wins may disappear when sparse gathers and host/device transfers dominate.

For a fair synthetic CPU/GPU comparison, keep rows, seed, bucket count, source,
and NumPy version fixed. This generator uses hashed IDs in part of its label
signal, so changing `--buckets` also changes synthetic labels; use a fixed
real labeled dataset for an isolated hash-budget quality comparison. At home,
compare the home CPU and RTX 4090 together rather than attributing all differences
from this office desktop to the GPU. For inference-only comparison, reuse the
same checkpoint weights on both devices.

Success means all three models train, persist and reload; measured results are
reported without claiming that synthetic accuracy or CPU numbers are RTX 4090
measurements. No minimum AUC or GPU speedup is assumed.
