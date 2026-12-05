# Lab 3: ranking 100 candidates

**Current real-data track:** [actual retrieved rows and trained CTR predictions](../../real-data-labs-walkthrough.html#lab3).
Unlike the historical recording below, this track scores the exact Criteo feature
rows selected by retrieval. It uses the real-trained logistic CTR checkpoint.
CPC bids, quality and conditional CVR are simulated; no Criteo conversion model
was trained. CPC order is `1000 * pCTR * bid`, independent of CVR.
[Local rerun commands](../REAL-DATA-LOCAL.md).

**Goal:** score a small retrieved set with CTR and conditional CVR models, keeping
probability definitions, bid units, and the business objective explicit.

## Completed CPU workshop

Open [the Lab 3 walkthrough](../../lab3-cpu-walkthrough.html) for actual full-input
examples, saved predictions, value calculations, alternative rankings, and CPU
timings from `artifacts\lab3-cpu-office-20261009`.

The run reuses Lab 1's logistic CTR checkpoint and trains a separate logistic CVR
checkpoint on 20,000 synthetic clicked examples: 16,000 train / 4,000 holdout,
five epochs, seed 43, four CPU threads. CVR holdout AUC is **0.5938**, log loss
**0.3261**. These modest results demonstrate the pipeline, not a production model.
The CVR data is not a set of real clicks or conversion labels from Criteo.

All 100 IDs come from the first-user efSearch-512 shortlist in Lab 2's
`analysis.json`. Candidate features and catalog attributes use independent seed
314159. They do not come from the retrieval embeddings. Each candidate has
13 numeric and 26 categorical fields; both checkpoint preprocessors are reused.
Keep feature records paired with their ad IDs when changing order.

For `ad-078834`, the actual results are:

| Quantity | Value |
|---|---:|
| CTR | 0.1428375840 |
| Conditional CVR | 0.1250834167 |
| Conversion probability per impression | 0.0178666130 |
| CPC bid, USD/click | 2.7788815298 |
| Bid-based expected CPM, USD | 396.928724 |
| Advertiser gross value, USD/impression, at USD 50/conversion | 0.893331 |
| Retrieval / CTR / seller / advertiser position | 1 / 63 / 22 / 47 |

The three model-based objectives share the same top candidate in this run, but
98 CTR positions and 97 advertiser-value positions differ from the seller order.
The top-scoring ad, `ad-069166`, is **frequency-capped**, not an auction winner.
Only 64 candidates pass the starter's US eligibility checks before an auction
floor. Lab 4 will apply those checks, quality, and pricing.

### Linked CPU replay (2026-10-09)

This separate run links the newer [Lab 1 CPU CTR checkpoint](../../artifacts/lab1-cpu-synthetic/ctr_logistic_cpu.pt)
and [Lab 2 efSearch-512 shortlist](../../artifacts/lab2-cpu-hnsw-512-200/retrieval.json).
A fresh logistic conditional-CVR model trained on 20,000 **synthetic clicked**
examples (seed 43, five epochs, four CPU threads); its 4,000-row holdout has
ROC AUC **0.5938** and log loss **0.3261**. The
[CVR comparison](../../artifacts/lab3-cpu-replay-20261009/cvr/comparison.json),
[checkpoint](../../artifacts/lab3-cpu-replay-20261009/cvr/cvr_logistic_cpu.pt),
and [100-candidate ranking](../../artifacts/lab3-cpu-replay-20261009/ranking.json)
are saved together. The CTR checkpoint is the separate 4,096-row, two-epoch
Lab 1 smoke run, not the 20,000-row workshop checkpoint described above.

```powershell
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m adtech_lab train --synthetic --target cvr --rows 20000 --models logistic --devices cpu --buckets 1024 --epochs 5 --batch-size 256 --threads 4 --seed 43 --output .\artifacts\lab3-cpu-replay-20261009\cvr
.\.venv\Scripts\python.exe -m adtech_lab rank --candidates 100 --seed 314159 --retrieval-report .\artifacts\lab2-cpu-hnsw-512-200\retrieval.json --ctr-checkpoint .\artifacts\lab1-cpu-synthetic\ctr_logistic_cpu.pt --cvr-checkpoint .\artifacts\lab3-cpu-replay-20261009\cvr\cvr_logistic_cpu.pt --output .\artifacts\lab3-cpu-replay-20261009\ranking.json
```

The top three by bid-based seller expected CPM are `ad-035871` ($1,754.14),
`ad-071736` ($1,528.68), and `ad-008005` ($1,502.20). Validation confirmed
100 unique IDs from that Lab 2 shortlist, the correct CTR/CVR checkpoint targets,
descending seller score, CPC expected-CPM arithmetic, and conditional-CVR
advertiser-value arithmetic (allowing float32 rounding). This ranking does
**not** apply eligibility or auction pricing; being first does not imply an
auction win. All features, labels, and catalog attributes remain synthetic.
Choose a new output directory when repeating these commands.

### Reproduce without overwriting the recorded run

From the project root, with the existing `.venv` and Lab 1/2 artifacts:

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '4'
$run = ".\artifacts\lab3-rerun-$(Get-Date -Format yyyyMMdd-HHmmss)"
$ctr = '.\artifacts\lab1-cpu-office-20261009\first\ctr_logistic_cpu.pt'
$retrieval = '.\artifacts\lab2-cpu-office-20261009\analysis.json'

.\.venv\Scripts\adlab.exe train --synthetic --target cvr --rows 20000 --models logistic --devices cpu --buckets 1024 --epochs 5 --batch-size 256 --threads 4 --iterations 1000 --warmup 100 --seed 43 --output "$run\cvr"
.\.venv\Scripts\adlab.exe rank --candidates 100 --seed 314159 --retrieval-report $retrieval --ctr-checkpoint $ctr --cvr-checkpoint "$run\cvr\cvr_logistic_cpu.pt" --output "$run\ranking.json"
```

For a dependency-light demonstration:

```powershell
.\.venv\Scripts\adlab.exe rank --candidates 100 --output .\artifacts\ranking-toy.json
```

Without checkpoints, the command clearly reports
`analytical_synthetic_demo_not_trained`. With checkpoints, it loads **two trained
models** and reuses each checkpoint's exact preprocessing. Targets are checked so
the same CTR checkpoint cannot silently masquerade as a CVR model.

Candidate attributes and context remain synthetic, even when IDs come from
retrieval. Criteo feature meanings are undisclosed; this scaffold does not pretend
that generated ad attributes are the real Criteo feature mapping. Its CVR dataset
is synthetic clicked examples, not conversion labels inferred from Criteo.

### Saved evidence and measured boundaries

The recorded folder contains `ranking.json` (Lab 4 input), `ranking-input.json`
(all 100 complete input records), `ranking.csv` (all scores and alternative
positions), complete single-ad `sample-input.json` / `sample-output.json`,
`analysis.json`, `ranking-evidence.npz`, and the persistent
`analyze_ranking.py` replay script. The NPZ contains both encoded model inputs,
both prediction arrays, CVR holdout labels/predictions, and raw durations.
The analysis includes source and checkpoint SHA-256 fingerprints.

| CPU boundary, 100 candidates/request | Mean ms | p99 ms | Rank requests/s |
|---|---:|---:|---:|
| Two raw-feature preprocessors + models + value + sort | 9.838 | 15.340 | 101.63 |
| Already-encoded tensors + models + value + sort | 1.667 | 2.658 | 599.77 |

Each path repeats the same request 500 times after 20 warmups, serially. A request
contains 100 candidate pairs and produces 200 model scores. Model loading,
retrieval, feature generation/fetch, HTTP, queues, and serialization are excluded.
The second row moves preprocessing outside the timer; it is not an end-to-end
deployment speedup. These are local wall-clock measurements, not service capacity
or an SLO. Peak memory was not measured.

Running `analyze_ranking.py` again replaces derived reports, CSV, samples, and
timings in its folder but leaves the checkpoints and original `ranking.json`
intact. The HTML is a dated static snapshot and does not auto-refresh.

## Units and formulas

Let `pCTR = P(click | impression, context)` and
`pCVR = P(conversion | click, context)`. For a click-attributed conversion:

```text
pConversionPerImpression = pCTR * pCVR
advertiserGrossValuePerImpression = pCTR * pCVR * conversionValueUSD
CPC expected CPM = 1000 * pCTR * bidUSDPerClick
CPA expected CPM = 1000 * pCTR * pCVR * bidUSDPerConversion
CPM expected CPM = bidUSDPerThousandImpressions
```

`ranking.json` ranks by expected seller revenue **at the bid**, before quality
adjustments and auction pricing, and
also exposes advertiser gross value. Gross value is **not profit**: it does not
subtract auction price, inference cost, or other costs. `auction.py` supports
CPC/CPA/CPM, while the generated ad catalog uses CPC for simplicity.
Quality factors are applied once, in the auction, not twice during ranking.
The conditional probability product follows the chain rule; it does not assume
click and conversion independence. View-through conversions are outside this
definition. The generated CPC seller score does not use CVR, while advertiser
gross value and CPA normalization do.

## Exercises

1. Alter bids, billing types, or calibration and inspect rank reversals.
2. Compare seller revenue with advertiser value, user experience, and compute
   cost; explain why a better offline AUC can still reduce business value.
3. Test a smaller ranker under the same p99 deadline. Count expired opportunities
   rather than crediting late high-quality predictions with hypothetical revenue.
4. Account for delayed conversions and attribution windows. If the model instead
   predicts conversion per impression, **do not multiply by CTR again**.

This lab scores one user's 100 candidates. It is not an entire exchange auction
and has no budget pacing, attribution engine, fraud detection, or real billing.
