# CPU / RTX 4090 Experiment Report

**Evidence run:** `rtx4090-20261204`  
**Scope:** eight local advertising-system labs, model comparisons, bounded inference and HTTP load sweeps, and worker-failure experiments.

## Executive interpretation

GPU acceleration was beneficial for the recorded MLP and DLRM-style training workloads and for their larger resident inference batches. It did not provide a universal latency improvement or establish greater end-to-end HTTP capacity. The logistic baseline achieved the strongest held-out AUC in this untuned experiment.

This is a local reference experiment, not a production benchmark, business-lift study, deployment certification, or cloud cost quotation.

## Experiment conditions

| Item | Recorded configuration |
| --- | --- |
| Host | Windows workstation; Intel Core i9-14900KF; 32 logical processors |
| GPU | NVIDIA GeForce RTX 4090, approximately 24 GiB VRAM; driver 610.88 |
| Dataset | 100,000 Criteo impression rows; 80,000 training and 20,000 held out |
| Models | Logistic regression, MLP, and DLRM-style |
| Precision | Float32 |
| Training comparison | Separate CPU/CUDA training runs with recorded evaluation metrics |
| Inference comparison | Identical CPU-trained checkpoints and source rows on both devices |
| Resident sweep | Seven batches per model/device; three trials; 20 warmups and 100 timed calls per trial; four CPU threads |
| HTTP sweep | MLP; one worker with one CPU thread; batches 1/64; offered rates 40/160/640 requests/s; six seconds per point |
| Worker scenarios | Logistic model; eight scenarios on each device; 15 seconds per scenario |

The host was shared and background applications, temperature, and clocks were not controlled. Device order was not randomized. These short trials do not provide confidence intervals or independently certified maximum capacity.

## Findings and complete comparisons

| Area | Finding | Source |
| --- | --- | --- |
| Training | MLP: 7.39 s CPU versus 2.15 s CUDA. DLRM-style: 8.11 s versus 2.48 s. Logistic: 2.70 s versus 2.18 s. | [Six training results](training-comparison.csv) |
| Predictive quality | Logistic held-out AUC: 0.7708 on both devices. More complex models did not improve AUC in this run. | [CPU training](cpu/lab1/outputs.json), [CUDA training](cuda/lab1/outputs.json) |
| Resident inference | At batch 4,096, CUDA/CPU throughput was 5.90x for MLP and 6.83x for DLRM-style; logistic was 0.65x. | [42 resident rows / 21 paired comparisons](inference-sweep/outputs.json) |
| Small-batch inference | At batch 1, CPU had lower resident p50 latency for all three models. The first tested CUDA throughput advantage was batch 1,024 for MLP and DLRM-style. | [Sweep inputs](inference-sweep/inputs.json), [sweep outputs](inference-sweep/outputs.json) |
| HTTP load | All tested 40/160 requests/s points were timely in this short run. At 640 requests/s, batch-1 timely fraction was 100.0% CPU versus 25.5% CUDA; batch-64 was 4.5% versus 4.2%. | [All 12 HTTP points](inference-sweep/outputs.json) |
| Worker failure | With one terminated worker, a circuit breaker increased timely fraction from 70.0% to 94.3% on CPU and from 70.0% to 94.4% on CUDA. | [Eight CPU scenarios](cpu/lab7/outputs.json), [eight CUDA scenarios](cuda/lab7/outputs.json) |

The detailed tables below retain all resident, HTTP-load, and worker comparisons. The per-lab JSON files also retain serving, retrieval, ranking, feedback, and capacity evidence. The [repository README](../../README.md) provides the leadership summary and the [GPU reproduction guide](../../labs/GPU-LOCAL.md) contains environment setup and execution commands.

## Resident inference: all 21 CPU/CUDA pairs

The table reports median trial p50 and median trial throughput. Throughput uses total measured time, not the reciprocal of p50. Inputs are 4,096 distinct held-out source rows; smaller batches select from those rows. Timing excludes input transfer, raw-feature preparation, network handling, and queues.

| Model | Batch | CPU p50 ms | CUDA p50 ms | CPU examples/s | CUDA examples/s | CUDA / CPU throughput |
| --- | --- | --- | --- | --- | --- | --- |
| logistic | 1 | 0.1793 | 0.4929 | 5457.8 | 1935.8 | 0.35x |
| logistic | 8 | 0.2134 | 0.4844 | 36410.8 | 15880.3 | 0.44x |
| logistic | 32 | 0.2126 | 0.6122 | 147444.4 | 50807.1 | 0.34x |
| logistic | 64 | 0.2167 | 0.6374 | 289676.6 | 98402.6 | 0.34x |
| logistic | 256 | 0.2268 | 0.6355 | 1097205.6 | 383568.9 | 0.35x |
| logistic | 1024 | 0.2623 | 0.6506 | 3829068.0 | 1567366.9 | 0.41x |
| logistic | 4096 | 0.4121 | 0.6390 | 9737265.0 | 6371299.3 | 0.65x |
| mlp | 1 | 0.1975 | 0.3856 | 4845.9 | 2425.5 | 0.50x |
| mlp | 8 | 0.2587 | 0.3996 | 30018.9 | 19382.8 | 0.65x |
| mlp | 32 | 0.2713 | 0.4759 | 111731.5 | 64129.8 | 0.57x |
| mlp | 64 | 0.2857 | 0.4691 | 210891.2 | 129279.6 | 0.61x |
| mlp | 256 | 0.4457 | 0.4672 | 550354.2 | 524171.3 | 0.95x |
| mlp | 1024 | 0.8030 | 0.4673 | 1177252.4 | 2083117.2 | 1.77x |
| mlp | 4096 | 2.7246 | 0.4490 | 1471365.8 | 8684479.5 | 5.90x |
| dlrm | 1 | 0.2347 | 0.5134 | 4116.7 | 1753.5 | 0.43x |
| dlrm | 8 | 0.3242 | 0.5587 | 23730.5 | 12423.4 | 0.52x |
| dlrm | 32 | 0.3587 | 0.6022 | 85516.2 | 48171.5 | 0.56x |
| dlrm | 64 | 0.4036 | 0.6031 | 153122.1 | 97153.3 | 0.63x |
| dlrm | 256 | 0.5905 | 0.6047 | 417985.8 | 395949.6 | 0.95x |
| dlrm | 1024 | 1.1460 | 0.6023 | 864111.0 | 1599160.4 | 1.85x |
| dlrm | 4096 | 4.2903 | 0.6202 | 933551.7 | 6376983.1 | 6.83x |

The first tested CUDA throughput advantage was batch 1,024 for MLP and DLRM-style. Logistic had no tested advantage. These are observed points, not universal crossover guarantees.

## MLP HTTP load: all 12 points

Each point lasts six seconds and runs once. Timely means within 100 ms of scheduled arrival, including client delay. Admission drops and HTTP failures count against offered work. Successful-only p99 does not measure availability.

| Device | Batch | Offered req/s | Offered timely | Timely req/s | Success p99 ms | Non-ok |
| --- | --- | --- | --- | --- | --- | --- |
| cpu | 1 | 40 | 100.0% | 39.9 | 23.10 | 0 |
| cpu | 1 | 160 | 100.0% | 159.9 | 16.52 | 0 |
| cpu | 1 | 640 | 100.0% | 640.0 | 4.32 | 0 |
| cpu | 64 | 40 | 100.0% | 40.0 | 26.51 | 0 |
| cpu | 64 | 160 | 100.0% | 160.0 | 31.31 | 0 |
| cpu | 64 | 640 | 4.5% | 27.5 | 1201.62 | 2978 |
| cuda | 1 | 40 | 100.0% | 40.0 | 22.82 | 0 |
| cuda | 1 | 160 | 100.0% | 159.8 | 17.02 | 0 |
| cuda | 1 | 640 | 25.5% | 159.8 | 875.51 | 1746 |
| cuda | 64 | 40 | 100.0% | 39.9 | 25.96 | 0 |
| cuda | 64 | 160 | 100.0% | 160.0 | 33.32 | 0 |
| cuda | 64 | 640 | 4.2% | 26.6 | 1352.76 | 2971 |

One batch-64 request contains 64 scored examples. More resident examples/second does not guarantee lower HTTP latency, and finite offered rates do not establish maximum service capacity.

## Logistic worker reliability: all 16 scenarios

Each scenario lasts 15 seconds. Healthy runs offer 80 requests/s and overloaded runs offer 600. The slow worker sleeps 200 ms; termination occurs around second 6. Workers have 32-request queues; client concurrency is 64; timeout/deadline is 500 ms; timely means within 100 ms.

| Device | Scenario | Offered within 100 ms | Timely req/s | Success p99 ms | Non-ok |
| --- | --- | --- | --- | --- | --- |
| CPU | one-healthy | 100.0% | 80.0 | 17.04 | 0 |
| CPU | two-healthy | 100.0% | 80.0 | 18.51 | 0 |
| CPU | one-overloaded | 79.5% | 472.6 | 447.32 | 977 |
| CPU | two-overloaded | 84.6% | 503.1 | 388.67 | 747 |
| CPU | slow-round-robin | 50.0% | 38.8 | 19.55 | 598 |
| CPU | slow-least-loaded | 93.5% | 74.2 | 352.63 | 0 |
| CPU | killed-no-breaker | 70.0% | 54.2 | 19.91 | 360 |
| CPU | killed-breaker | 94.3% | 73.0 | 18.57 | 68 |
| CUDA | one-healthy | 100.0% | 80.0 | 20.77 | 0 |
| CUDA | two-healthy | 100.0% | 80.0 | 24.92 | 0 |
| CUDA | one-overloaded | 65.6% | 390.5 | 568.34 | 1715 |
| CUDA | two-overloaded | 23.6% | 140.7 | 657.10 | 3516 |
| CUDA | slow-round-robin | 50.0% | 38.7 | 24.18 | 598 |
| CUDA | slow-least-loaded | 93.5% | 73.4 | 368.87 | 0 |
| CUDA | killed-no-breaker | 70.0% | 54.2 | 21.71 | 360 |
| CUDA | killed-breaker | 94.4% | 73.1 | 23.73 | 67 |

Two CUDA workers share one physical GPU. These observations do not establish multi-node scaling, independent GPU fault domains, or restart/failback behavior.

## Evidence index

Each lab has separate `inputs.json` and `outputs.json` publications under the CPU and CUDA folders.

| Lab | CPU output | CUDA output | Interpretation boundary |
| --- | --- | --- | --- |
| 1. Training | [Results](cpu/lab1/outputs.json) | [Results](cuda/lab1/outputs.json) | Separate trained weights; row-order holdout, not a random population sample |
| 2. Retrieval | [Results](cpu/lab2/outputs.json) | [Results](cuda/lab2/outputs.json) | Representation extraction can use CUDA; FAISS search remains CPU work |
| 3. Ranking | [Results](cpu/lab3/outputs.json) | [Results](cuda/lab3/outputs.json) | Historical click prediction; commercial fields and conversion probabilities are simulated |
| 4. Auctions | [Results](cpu/lab4/outputs.json) | [Results](cuda/lab4/outputs.json) | CPU commercial-rule mechanics, not live bidding or payment settlement |
| 5. Serving | [Results](cpu/lab5/outputs.json) | [Results](cuda/lab5/outputs.json) | Separate resident, ONNX host-I/O, and HTTP measurement boundaries |
| 6. Feedback | [Results](cpu/lab6/outputs.json) | [Results](cuda/lab6/outputs.json) | CPU/SQLite historical replay, not Kafka or automatic retraining |
| 7. Workers | [Results](cpu/lab7/outputs.json) | [Results](cuda/lab7/outputs.json) | Same host; two CUDA workers share one physical GPU |
| 8. Capacity | [Results](cpu/lab8/outputs.json) | [Results](cuda/lab8/outputs.json) | Local planning arithmetic; scaling and USD rates remain assumptions |

The [manifest](manifest.json) records evidence checksums, publication exclusions, provenance, and source hashes at publication. The [Windows GPU package snapshot](requirements-windows-gpu.txt) and [environment setup](../../labs/GPU-LOCAL.md#environment-setup) document the tested runtime.

## Reproduce and inspect

1. Follow the [repository setup instructions](../../README.md#getting-started), using Python 3.11 or 3.12 and the documented GPU dependencies.
2. Verify CUDA executes successfully before starting the GPU sequence.
3. Review Criteo's data terms, then run `.\scripts\run_gpu_labs.ps1 -InferenceSweep` from the repository root. Use a fresh run identifier and output directory.
4. Inspect the new `recordings\<run-id>\manifest.json`, training comparison CSV, per-lab JSON files, and optional inference-sweep outputs. Keep the published report separate when comparing with a fresh run.

Raw Criteo data, real-data-trained weights, complete request fixtures, vector indexes, and feedback databases must be regenerated locally. The repository intentionally does not distribute them. Rerunning can produce different weights and timing results.

## Limitations and data terms

Resident inference excludes input transfer, preprocessing, networking, and queues. Its throughput must not be substituted for HTTP capacity. One batch-64 HTTP request contains 64 scored examples; resident batch 4,096 is not a supported HTTP request.

Timely fractions count offered work, including admission drops and failures. Successful-response p99 alone does not describe availability. Local load trials do not establish production p99 or fleet-scale performance.

No TensorRT, Triton, Kafka broker, Azure operation, multi-node network, live advertising traffic, or causal revenue experiment was executed in this recorded run.

Criteo supplied historical click labels, not conversion labels. The attributed examples and data-derived adaptations retain the original [Criteo release terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) restrictions.
