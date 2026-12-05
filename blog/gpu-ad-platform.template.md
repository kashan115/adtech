# From a click to a GPU: build and measure an ad platform in eight labs

What happens between opening a page and seeing an advertisement? A system has
to find candidates, predict useful outcomes, apply commercial rules, return an
answer before its deadline, and record what happened. A fast neural network is
only one piece of that system.

This tutorial follows **100,000 real Criteo impression rows** through eight
local labs on an **NVIDIA GeForce RTX 4090**, with fresh CPU comparisons.
You will see the actual input/output contracts, commands, results, and places
where a GPU does not help. This is a learning system, not a production DSP.

[![Ad-platform decision path and learning loop, with conceptual production steps distinguished from measured labs](gpu-pipeline.svg)](gpu-pipeline.svg)

The diagrams use the same pastel-box-and-arrow format as the earlier blog.
On a narrow screen, scroll a diagram sideways; select it to open the full-size SVG.
The overview's top lane is conceptual architecture, not a claim that the
benchmark executes a complete production request path.

**Evidence run:** `{{run_id}}`. Dates inside evidence are UTC. The tables and
worked examples below are generated from saved JSON, not typed benchmark claims.
The [evidence manifest]({{evidence}}/manifest.json) pins published file hashes.
Original recordings elsewhere in the repository have not been overwritten.

[TOC]

## Start here: the whole platform is a small shop

Imagine you run a noticeboard with **one empty advertising slot**. A hundred
advertisers might want it. You cannot ask every advertiser a slow question
while the reader waits.

The eight labs answer eight ordinary questions, in order:

| Step | Plain question | What you hand to the next step |
|---|---|---|
| 1. Learn | From past examples, how likely is a click? | A saved prediction recipe: the checkpoint |
| 2. Retrieve | Which 100 candidates should we even consider? | A shortlist of exact source-row IDs |
| 3. Rank | Which candidate has the greatest expected value? | Candidates with probabilities, bids and scores |
| 4. Auction | Who is allowed to win, and at what price? | A winner, a price, or an explicit no-fill |
| 5. Serve | Can software return the prediction before a deadline? | HTTP responses, latency and error evidence |
| 6. Remember | What happened, without counting the same event twice? | Durable events and current counters |
| 7. Fail safely | What if one worker slows down or disappears? | Timely-success measurements, not just happy-path speed |
| 8. Plan | Given measured service and stated assumptions, what might we need? | A worksheet, not a deployed cloud platform |

This is a teaching chain, **not one fully integrated live request path**.
The benchmark serves the prediction model directly; it does not run retrieval,
auction and a feedback lookup on every HTTP request. Lab 6 does not retrain
the model automatically.

**A number you can explain to a friend:** if click probability is 0.02 and
the bid is $1 per click, expected value is $0.02 per impression, or $20 per
1,000 impressions. That does not promise a click, an invoice or $20 of real
revenue. It is an expectation under those assumed inputs.

**Choose one route.** To understand, read the story and each lab's input/output
first. To run everything, do section 1's environment setup, then jump to
section 12's single runner. The individual commands are the alternative
step-by-step route; do not run both routes into the same output folders.

## 0. First understand what is real

| Real and measured | Explicitly simulated or assumed |
|---|---|
| Criteo feature rows and historical binary click labels | Candidate/user identities: row proxies, not identified real ads or people |
| Logistic, MLP and DLRM-style model training on CPU and CUDA | Query vectors: noisy versions of learned row representations |
| FAISS CPU retrieval and exact-neighbor agreement | CPC bids, quality, countries, frequency counts and conditional conversion probability |
| CUDA PyTorch, CUDA ONNX Runtime, and local PyTorch HTTP serving | Replica scaling and dollar prices in the architecture worksheet |
| SQLite replay and actual slow/killed worker processes | Historical clicks are not caused by the simulated auction |

No Azure resources, Kafka broker, TensorRT engine, Triton server, GPU fleet,
or multi-node network were used. A provider appearing in an installed library
does not mean its server or engine was executed.

Criteo supplied **click labels, not conversion labels**. The sample is a
consecutive prefix rather than a random population sample. Its click fraction
is not a forecast of live CTR, and predicted probabilities are not established
as calibrated production probabilities. Keep those limits in mind whenever
money appears in an example.

## 1. Prepare the Windows GPU environment

The measured host has an Intel Core i9-14900KF, 32 logical processors, an RTX
4090 with about 24 GiB VRAM, and NVIDIA driver {{driver}}. Python is {{python_version}}.
Training uses four CPU threads; serving workers use one each.

Start from the repository root. Check the driver before installing packages:

```powershell
nvidia-smi
python --version
python -m venv .venv
```

These are the **versions that actually worked on this host**:

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[ml,retrieval,serve,export-gpu,dev,docs]" "numpy==2.2.6" "faiss-cpu==1.12.0" "onnxruntime-gpu==1.20.2"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(8,device='cuda').sum().item())"
```

The last line executes GPU work; a driver listing by itself would not prove
PyTorch can use CUDA. PyTorch wheels include their matching CUDA runtime; this
recipe did not require a separate CUDA Toolkit installation.

**Do not install `export` and `export-gpu` together.** They select CPU and GPU
distributions that share the same `onnxruntime` import namespace. If switching,
uninstall the other runtime distribution first. The GPU distribution also
supports CPU execution, so it can produce both comparison runs.

There were real setup failures worth documenting: PyTorch 2.11 failed to load
`c10.dll`; ONNX Runtime GPU 1.26.0, 1.23.2 and 1.21.0 failed during native import;
FAISS 1.16.0 crashed during HNSW preparation. The versions above resolved those
observed failures. This establishes a working combination, not a diagnosis of
every upstream cause or a claim that those releases fail everywhere.

{{environment_note}} Each report records its own environment. The
[package snapshot]({{evidence}}/requirements-windows-gpu.txt) describes the final
environment, not every earlier failed attempt. New runs can produce different
weights and timings.

## 2. Download and trace the input data

Review [Criteo's original release terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/)
before downloading. These examples and data-derived adaptations retain
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):
attribute Criteo, preserve noncommercial/share-alike terms, and do not infer
permission for production use from this tutorial.

Create a new run name so frozen evidence is never overwritten:

```powershell
$run = "rtx4090-" + (Get-Date -Format "yyyyMMdd-HHmmss")
$data = ".\data\criteo-$run"
$root = ".\artifacts\$run"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment download --rows 100000 --output $data
```

**Input:** a public compressed Criteo archive. **Process:** stream past its
unlabeled test member, then retain exactly 100,000 labeled training rows.
**Outputs:** `train.txt` and `source.json` inside `$data`.

{{source_receipt}}

The downloader transferred much more than the retained sample because it had
to stream past the test member. It caps compressed transfer at 1 GiB.
The SHA-256 receipt identifies the saved prefix. It does **not** verify the
complete archive MD5 or the final gzip CRC; the complete archive was not read.

Each row contains one binary label, 13 numeric features, and 26 categorical
features. Original column semantics are anonymized. Missing numeric values are
encoded as zero, numeric transforms are fitted on training rows only, and
categorical values are deterministically hashed into field-specific embeddings.

Here is one actual held-out input, not a fabricated feature example:

{{feature_example}}

The publisher deliberately retains only three attributed raw-feature examples.
The full dataset, trained weights, full prediction CSVs, complete 64-row serving
fixture, vectors and database remain in ignored local folders.

## 3. Lab 1: learn the probability of a click

[![Lab 1 workflow: split real rows, train on 80K, and evaluate on a separate 20K holdout](lab1-training.svg)](lab1-training.svg)

**Goal:** given the 39 features of an impression, estimate `P(click | features)`.

**Think of it as learning from marked homework.** Each past impression has
features and a known answer: click (1) or no click (0). Training adjusts the
recipe using the training pages; the holdout pages check whether it learned
something useful instead of merely memorizing those pages.

**Input:** first 80,000 rows for training, final 20,000 for holdout. This is a
row-order split, not a verified time split. **Output:** three model checkpoints,
20,000-row holdout prediction CSVs, metrics, preprocessing and hash receipts.

```powershell
foreach ($device in @("cpu", "cuda")) {
    .\.venv\Scripts\python.exe -m adtech_lab.criteo_experiment run --data $data --output "$root\training-$device" --device $device --buckets 4096 --embedding-dim 16 --epochs 5 --batch-size 512 --threads 4 --iterations 1000 --warmup 100 --seed 42
}
```

The logistic model combines numeric weights and one learned scalar per hashed
category. The MLP concatenates numeric features and category embeddings, then
uses nonlinear hidden layers. The DLRM-style model adds pairwise feature
interactions. All use Adam, learning rate 0.001, five epochs and float32.

An **epoch** is one pass through training data; a **batch** is the group used for
one optimizer update. The holdout labels never update the weights or numeric
normalization. A checkpoint stores both weights and preprocessing, so serving
can apply the same transformations.

{{training_table}}

AUC measures how well clicks rank above non-clicks: higher is better.
Log loss measures the quality of predicted probabilities and penalizes confident
mistakes: lower is better. More model complexity does not guarantee better
generalization on this small, untuned prefix.

{{training_observation}}

These are **separately trained** CPU/CUDA models with matching configurations,
not the same weights moved between devices. The same seed does not promise
bit-identical cross-device optimization. GPU kernels, minibatch transfers,
launch overhead, and loss synchronization all contribute to training time.
We used the logistic model downstream as an explicit teaching choice after
seeing these holdout results, not as a new independent model-selection test.

One real held-out prediction comparison:

{{prediction_example}}

**Teach it back:** does a predicted `0.2` mean the label must be `1`?
No. It is a probability estimate, not the historical answer. A single observed
no-click does not by itself prove a 20% prediction wrong. Compare many held-out
predictions using the metrics above.

## 4. Lab 2: retrieve 100 candidates instead of scoring everything

[![Lab 2 workflow: encode real rows on CPU or CUDA, search CPU FAISS indexes, and preserve the 100 returned row identities](lab2-retrieval.svg)](lab2-retrieval.svg)

**Think of it as a library index.** Before reading every book, find a short
shelf of plausible matches. An embedding is a list of learned numbers used
to compare rows; a nearest-neighbor index searches those lists quickly.

**Input:** all 100,000 feature rows and the CPU-trained MLP checkpoint.
**Process:** take its 64-dimensional penultimate-layer activations, normalize
them, generate 10,000 seeded noisy row-proxy queries, and compare FAISS exact
inner-product search with HNSW approximate search.
**Output:** 100 candidate row indices per query, recall/latency reports and local
vector/index files. The first query's exact returned IDs feed Lab 3.

```powershell
foreach ($device in @("cpu", "cuda")) {
    .\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training "$root\training-cpu" --output "$root\$device" --stage prepare --device $device
}
```

This preparation command also executes Labs 3, 4 and 6. The CUDA path uses CUDA
for MLP representation extraction and logistic ranking. **FAISS search remains
CPU on both paths**; `faiss-cpu` is not a GPU index.

{{retrieval_table}}

Recall@100 is the overlap with exhaustive nearest neighbors, not relevance,
CTR or business lift. HNSW trades search work and memory for approximate
agreement. The two HNSW settings construct independent graphs, so their
differences are not an isolated same-graph search-budget experiment.

The MLP is not a trained user/ad two-tower retrieval model. Queries and candidate
identities are proxies, and the catalog contains both training and holdout rows.
This lab demonstrates mechanics, not held-out real-ad retrieval quality.
CPU/CUDA activations and approximate graph construction can yield slightly
different shortlists; each pipeline preserves its own exact row identity.

**Teach it back:** does 99% recall mean 99% of people clicked? No. Here it means
the approximate shortlist mostly agrees with exact vector search. The common
mistake is treating search agreement as real-ad relevance.

## 5. Lab 3: turn predictions and bids into a ranking

[![Lab 3 workflow: score the retrieved rows with identical weights, combine CTR with simulated bids, and sort expected values](lab3-ranking.svg)](lab3-ranking.svg)

**Think of it as comparing expected earnings, not just popularity.** An ad
with twice the predicted click chance can still have lower expected value
if its per-click bid is much smaller.

**Input:** those exact 100 retrieved rows, the same CPU-trained logistic weights
on the selected device, and seeded simulated commercial fields.
**Process:** predict CTR, then rank CPC candidates by expected CPM:

```text
expected dollars per 1,000 impressions = 1000 x P(click) x dollars per click
```

The factor 1,000 converts per-impression expected revenue into CPM units.
It does not mean 1,000 clicks or 1,000 HTTP requests.

{{ranking_example}}

**Output:** the full sorted candidate list with source-row mapping, predictions,
bids, quality and expected values. Check the Lab 3 input/output links below to
trace any candidate back to its exact original row index.

The conditional conversion probability is sampled, not learned from Criteo.
It does not affect the CPC ranking objective here. Advertiser conversion value
is a different objective from platform CPC revenue. These dollar values are
illustrative mechanics, not measured earnings or proof of calibration.

**Teach it back:** if probability doubles and the CPC bid halves, what happens
to expected CPM? It stays the same: their product is unchanged. Do not mix
dollars per click with dollars per 1,000 impressions.

## 6. Lab 4: eligibility, quality and an auction price

[![Lab 4 workflow: check eligibility, order by quality-adjusted value, and return a winner and price or no fill](lab4-auction.svg)](lab4-auction.svg)

**Think of it as a race with entry rules.** A fast runner who is not eligible
cannot win. Ranking comes first; checking country, budget and frequency rules
can remove its apparent leader. Pricing is then a separate question.

**Input:** Lab 3's unchanged ranked candidates. **Process:** reject inactive ads,
wrong-country ads, exhausted budgets, frequency-capped ads and below-floor ads.
Order remaining candidates by `expected_CPM x quality^exponent`.

For second price with exponent 1 and zero score increment, the unbounded
threshold is `runner_score / winner_quality`. The implementation applies the
CPM floor and never charges more than the winner's unadjusted expected CPM.

{{auction_example}}

**Output:** winner, clearing eCPM, eligible count and rejection reasons for
first-price, second-price, no-quality and deliberately no-fill cases.
Rejection flags can overlap, so summing flag counts need not equal rejected ads.

An eligible winner can differ from the highest original ranking candidate.
These are snapshot budget checks, not atomic budget reservations or pacing.
The eCPM price is an educational conversion, not actual CPC settlement.
Auction rules run on CPU: moving ordinary business checks to CUDA is not the goal.

**Teach it back:** must the highest Lab 3 score win? No; it can be ineligible,
and quality can change ordering. If nobody qualifies, `winner: null` is the
correct no-fill result, not a reason to invent a winner.

## 7. Lab 5: serve the same model on CPU and GPU

[![Lab 5 diagram: separate PyTorch resident, ONNX host I/O, and end-to-end HTTP timing boundaries](lab5-serving.svg)](lab5-serving.svg)

**Think of it as opening a counter around the recipe.** The model does the
calculation; the service must also receive a request, check its shape, wait
for a worker and send the answer back. A faster calculator does not remove
the counter's other work.

Now isolate **inference placement**, not training: both pipelines load exactly
the same CPU-trained logistic checkpoint. The CUDA-trained models from Lab 1
remain a separate training comparison.

**Input:** held-out rows 80,001 through 80,064, in batches 1, 8, 32 and 64.
**Outputs:** exported ONNX, parity checks, model-forward timings, real HTTP
request/response samples and worker cleanup receipts.

```powershell
foreach ($device in @("cpu", "cuda")) {
    .\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training "$root\training-cpu" --output "$root\$device" --stage serve --device $device --onnx-provider $device --base-port 19380
}
```

### Three different timing boundaries

PyTorch model-forward measurements use preprocessed resident tensors, 100 warmup
calls, 1,000 timed calls and CUDA synchronization. They include sigmoid here,
unlike Lab 1's logits-forward timing. They exclude parsing, feature transforms,
network and queues.

ONNX `session.run` uses host NumPy inputs and returns host outputs, including
host/device copies when using CUDA. It is not a pure GPU-kernel or resident
I/O-binding comparison. Numerical parity is checked at each batch size.

HTTP uses the PyTorch service on loopback, with preprocessing, queueing,
serialization and client scheduling included. Four ten-second trials offer
40 requests per second, one for each batch size. Fixed payload reuse is not a
production traffic distribution or a dynamic-batch-fill experiment.

{{serving_table}}

{{gpu_proof}}

{{serving_observation}}

### Why isn't the GPU faster? Are these results correct?

**Yes, these results are plausible for this tiny model and these small batches.
They do not mean CPU and GPU performance is generally the same.** Compare the
actual measurements rather than just the similar request-throughput numbers:

{{cpu_gpu_explainer_table}}

There are five important reasons to interpret this comparison carefully:

1. **The logistic model does very little computation.** Its numeric linear layer
   and small embedding lookups do not provide the large parallel operations
   that make a 4090 useful. Launching many small GPU kernels and synchronizing
   can cost more than the work being accelerated. That is consistent with the
   measured latency; we did not profile a complete breakdown of those costs.
2. **The inference batches contain only 1 to 64 rows.** A GPU benefits when enough
   independent work can run together. These small batches need not amortize
   launch overhead, even though the same GPU trains the MLP and DLRM-style model
   faster. Training includes forward computation, gradients and optimizer work,
   so its workload is different from one small inference.
3. **The HTTP benchmark deliberately offers only 40 requests/second.** If both
   devices keep up, both return about 40 requests/second. That is the offered
   traffic limit, **not their maximum capacity**. Similar achieved throughput
   at this rate does not establish equal peak throughput.
4. **Model execution is only part of HTTP latency.** Compare sub-millisecond
   model-forward time with the much larger HTTP latency in the table.
   Preprocessing, Python, serialization, queues and scheduling also contribute.
   Accelerating one small component cannot remove the rest; this run does not
   separately attribute the HTTP overhead to each component.
5. **The timing boundaries are different.** PyTorch's resident-tensor benchmark
   excludes CPU/GPU input transfers, but still includes launch/synchronization
   overhead. ONNX's host-input/host-output CUDA benchmark includes transfers.
   HTTP includes the service path. Do not explain all three measurements as
   transfer overhead or treat them as equivalent GPU-kernel benchmarks.

CUDA really executed: the provider audit above records actual CUDA node events,
not merely an installed provider name. The inference result is not explained by
a hidden fallback to CPU. Similar CPU/CUDA prediction values are also expected:
moving the same weights between devices should preserve the predicted answer,
not change its meaning.

**Practical conclusion:** the measured CPU path has lower single-request latency
for this logistic model. The GPU already helps the larger training workloads,
but this experiment does not establish an inference cost advantage for GPU.
A GPU speedup is something to measure for a workload, not something to promise.

{{sweep_section}}

**Requests are not examples.** At batch 64, one request contains 64 scored rows.
Neither unit automatically equals 64 ad opportunities: an opportunity could
require 100 candidate scores. Keep units consistent when comparing throughput.

The service exposes `/health`, `/ready`, `/metrics` and `/predict`.
A valid request has `{"records":[...]}`; each record has exactly 13 numeric
and 26 categorical entries. Extra fields and invalid shapes fail validation.
Overload can return 429, an unavailable worker 503, and a deadline 504.
Prediction output contains probabilities and model version.

To inspect an actual new batch-1 HTTP response yourself, in a separate terminal:
open that terminal in the repository root and set its own `$root` variable.
The recorded folder is shown here; substitute your fresh run's folder if needed.

```powershell
$root = ".\artifacts\{{run_id}}"
.\.venv\Scripts\python.exe -m adtech_lab serve --checkpoint "$root\training-cpu\ctr_logistic_cpu.pt" --device cuda --host 127.0.0.1 --port 19390 --threads 1
```

Then in the terminal where `$root` is defined:

```powershell
$fixture = Get-Content "$root\cuda\local-request-records.json" -Raw | ConvertFrom-Json
$body = @{ records = @($fixture.records[0]) } | ConvertTo-Json -Depth 10
Invoke-RestMethod http://127.0.0.1:19390/ready
Invoke-RestMethod http://127.0.0.1:19390/predict -Method Post -ContentType "application/json" -Body $body
```

Stop that manually started server with Ctrl+C. The experiment runner starts,
checks readiness and stops its own workers automatically. Never expose this
unauthenticated learning service publicly.

**Teach it back:** if both devices return 40 requests/s when offered 40,
are their limits equal? We do not know. We supplied only 40. Compare response
time, failures and timely work under the higher tested loads as well.

## 8. Lab 6: replay clicks without counting duplicates

[![Lab 6 workflow: historical labels become deduplicated SQLite events and replay-safe counters](lab6-feedback.svg)](lab6-feedback.svg)

**Think of it as keeping receipts.** Saving a receipt and updating your account
balance are different operations. If a courier delivers the same receipt
twice, you must not credit the balance twice. A click may even arrive before
its matching impression in the replay.

**Input:** all 20,000 held-out observed click labels, wrapped in generated
impression/click events. IDs and replay timestamps are simulated.
**Process:** append to SQLite, deliver events in reverse order, consume in chunks,
try duplicate appends, then run a second consumer.

{{feedback_example}}

**Output:** materialized impression/click/conversion counters, backlog,
duplicate/replay audit and sample features.
The event ID prevents duplicate appends; the materializer prevents replay from
applying the same fact again. Reversed delivery exercises clicks arriving before
their impression. A durable log and a materialized feature view solve different
problems: appending alone does not make the feature view current.

This lab runs on CPU and SQLite, not GPU and not Kafka. Historical labels are
replayed regardless of which ad won the simulated auction. Online counters do
not feed or retrain the static CTR model. A real update path would require
point-in-time features, mature labels, fresh evaluation and controlled rollout.

**Teach it back:** should replaying the same event IDs double the counters?
No. The saved duplicate/replay results should show no second application.
Historical click replay also does not prove that our toy auction caused clicks.

## 9. Lab 7: measure what happens when workers misbehave

[![Lab 7 workflow: start owned workers, run bounded fault scenarios, count timely work, and verify cleanup](lab7-workers.svg)](lab7-workers.svg)

**Think of it as two checkout clerks.** One can be alive but so slow that
customers miss their deadline. Sending equal work to both is not always wise.
A circuit breaker temporarily avoids a repeatedly failing counter; its
rejections still count as customers we did not serve.

**Input:** one fixed held-out row and the same logistic checkpoint.
**Process:** run one/two healthy workers, overload them, delay a worker, and
actually terminate a worker with/without a circuit breaker.

```powershell
foreach ($device in @("cpu", "cuda")) {
    .\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training "$root\training-cpu" --output "$root\$device" --stage distribute --device $device --base-port 19380
}
```

Each of eight scenarios lasts 15 seconds. Healthy runs offer 80 requests/s;
overload offers 600. The slow worker sleeps 200 ms; worker termination occurs
around second 6. Each worker has a 32-request queue; client concurrency is 64,
timeout/deadline is 500 ms, and timely service means within 100 ms.

{{worker_table}}

**Output:** outcomes for all offered work, successful-response latency,
SLO goodput, sampled queues, fault evidence and owned-process cleanup.
An SLO is a service-level objective; here the target is that 99% of offered
requests succeed within 100 ms.

A p99 computed only from successful responses can look fine while many requests
fail or never enter the server. Read success fraction and timely goodput beside
latency. Circuit drops count against availability. Least-loaded routing uses
client-observed in-flight work, not an omniscient scheduler.

Two CUDA workers share **one physical RTX 4090**. They are two processes, not
two GPUs or two fault-independent hosts. These single short trials do not
certify maximum capacity, sustained p99 or statistical superiority of a router.
Queue depths are sampled; no automatic restart or failback is tested.

**Teach it back:** if ten customers succeed quickly but ninety are rejected,
is a low success-only p99 enough? No. Check the fraction of all offered work
completed within the deadline. Two counters in one building also do not
protect against losing that building.

## 10. Lab 8: reason about capacity without pretending to deploy

[![Lab 8 workflow: combine observed goodput with stated assumptions to calculate an illustrative capacity and cost worksheet](lab8-capacity.svg)](lab8-capacity.svg)

**Think of it as a staffing worksheet.** If one clerk demonstrably serves a
certain number of customers on time, divide demand by usable service to get
an illustrative staffing count, then reserve room for failure. A spreadsheet
cannot prove new clerks, GPUs or cloud machines scale independently.

**Input:** measured one-worker timely goodput, the sample click fraction, and
explicitly assumed demand, headroom and prices.
**Process:** local arithmetic, not cloud provisioning:

```text
active replicas = ceil(target requests/s / (observed timely requests/s x usable fraction))
provisioned replicas = active replicas + reserve
```

```powershell
foreach ($device in @("cpu", "cuda")) {
    .\.venv\Scripts\python.exe -m adtech_lab.real_data_labs --data $data --training "$root\training-cpu" --output "$root\$device" --stage design --device $device
}
```

{{capacity_table}}

**Output:** illustrative replica/cost worksheets, stream-volume arithmetic and
Azure service mapping. The generic GPU calculator's 2,000 requests/s/GPU and
all prices are assumptions, not measured RTX 4090 or Azure capacity.
The CUDA worker's achieved goodput at 80 offered requests/s is likewise **not**
a saturation ceiling or a basis for a GPU fleet purchase.

Possible Azure equivalents include AKS compute, Blob/ADLS records, Event Hubs
events, a low-latency feature store, model registry and Azure Monitor. Choosing
those services, regions, quotas, failure domains and real prices requires a
separate architecture/deployment task. No cloud login or API call was made.

**Teach it back:** does changing an assumed GPU rate from 2,000 to 4,000 make
the GPU faster? No. It only changes a calculator input. Actual capacity and
cloud price still need to be measured or quoted for the target system.

## 11. Where every input and output lives

{{input_output_links}}

Each `inputs.json` states whether it contains the complete input, a specification
plus local path, or a limited example. The publication does not disguise a
three-row example as the full 64-row benchmark fixture.
Each `outputs.json` carries the relevant recorded result. Large queue sample
series are omitted from public reports; the full original reports remain local.

```text
data\criteo-<run>\                  raw rows + download receipt (local)
artifacts\<run>\training-cpu\       CPU weights + full prediction CSVs (local)
artifacts\<run>\training-cuda\      CUDA weights + full prediction CSVs (local)
artifacts\<run>\cpu\lab2..lab8\      full CPU reports, vectors and database
artifacts\<run>\cuda\lab2..lab8\     full CUDA-path reports and local inputs
artifacts\<run>\inference-sweep\    resident trials + per-point full HTTP reports
recordings\<run>\cpu\lab1..lab8\     scoped input/output evidence
recordings\<run>\cuda\lab1..lab8\    scoped input/output evidence
recordings\<run>\inference-sweep\   scoped sweep input/output JSON, if requested
blog\gpu-ad-platform.md             this generated article
blog\gpu-ad-platform.html           the offline browser version
```

## 12. Reproduce the complete experiment

After reviewing the terms and installing the environment, this command downloads
fresh data, trains on both devices, runs both connected pipelines sequentially
to avoid self-contention, and publishes scoped evidence:

```powershell
$run = "rtx4090-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\scripts\run_gpu_labs.ps1 -RunId $run -InferenceSweep
```

For this complete-script route, run only the environment setup in section 1
first; do not execute section 2's download or the individual lab commands.
The script creates the data/output paths itself.

Use the individual commands above **or** the complete script, not both with the
same output folders. Fresh-run stages intentionally refuse to overwrite existing
outputs. The script's explicit `-SkipDownload`, `-SkipTraining` and `-SkipPrepare`
flags reuse completed prerequisites; they do not silently skip failed stages.
Inspect partial results after a failure, preserve them under a named failed-run
folder, and use fresh output for the affected stage.

**Data provenance for this run:** {{sample_reuse_note}}
For your own new run, put both verified files
in `data\criteo-<your-run-id>` before using `-SkipDownload`; otherwise use the
normal download route. An old download timestamp is not a new download claim.

If training already exists and you want **only** the added inference experiment,
use a fresh sweep directory (this does not rerun or overwrite the eight labs):

```powershell
$root = ".\artifacts\{{run_id}}"
.\.venv\Scripts\python.exe -m adtech_lab.inference_sweep --training "$root\training-cpu" --data ".\data\criteo-{{run_id}}\train.txt" --output "$root\inference-sweep-extra"
```

To inspect the saved eight-lab evidence without starting a server:

```powershell
$evidence = ".\recordings\{{run_id}}"
Get-Content "$evidence\cpu\lab3\inputs.json" -Raw
Get-Content "$evidence\cpu\lab3\outputs.json" -Raw
Get-Content "$evidence\cuda\lab5\outputs.json" -Raw
```

Read `inputs.json` as **what we supplied** and `outputs.json` as **what happened**.
For example, find a candidate's ID in the Lab 3 output and use the source-row
mapping to trace it back to the exact retrieved row. Keep the CPU and CUDA
folders separate; a CUDA folder does not mean every stage inside used a GPU.

Build the article and validate the code:

```powershell
.\.venv\Scripts\python.exe .\scripts\build_gpu_blog.py --evidence ".\recordings\$run"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests scripts
Start-Process .\blog\gpu-ad-platform.html
```

The HTML has no remote scripts, fonts or stylesheets. It opens offline; local
evidence links require the repository's accompanying `recordings` directory.
The nine SVG diagrams use matching pastel process boxes and arrows, with
decision and learning lanes in the overview. External references
require internet. Print the HTML to save a reading copy.

## What this experiment teaches

A GPU is a placement and workload decision, not an automatic speedup switch.
Measure training, resident inference and end-to-end serving separately.
Preserve row identity through retrieval and ranking. Keep probability and
commercial units explicit. Test failures instead of reporting only happy-path
latency. Finally, keep real observations, simulations and future deployment
assumptions visibly separate.

The next evidence needed for a production decision would be representative
traffic, larger/tuned workloads, repeated sustained load trials, calibrated
probabilities, actual target-cloud measurements and proper operational controls.
None of those are implied by this local educational run.
