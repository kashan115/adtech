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

The [complete technical narrative](../../blog/gpu-ad-platform.md) includes all resident, HTTP, serving, retrieval, and worker comparison tables, worked examples, commands, and interpretation. The [repository README](../../README.md) provides the leadership summary and reproduction entry point.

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

The [manifest](manifest.json) records evidence checksums, publication exclusions, provenance, and source hashes at publication. The [Windows GPU package snapshot](requirements-windows-gpu.txt) and [environment setup](../../blog/gpu-ad-platform.md#1-prepare-the-windows-gpu-environment) document the tested runtime.

## Reproduce and inspect

1. Follow the [repository setup instructions](../../README.md#getting-started), using Python 3.11 or 3.12 and the documented GPU dependencies.
2. Verify CUDA executes successfully before starting the GPU sequence.
3. Review Criteo's data terms, then run `.\scripts\run_gpu_labs.ps1 -InferenceSweep` from the repository root. Use a fresh run identifier and output directory.
4. Inspect the new `recordings\<run-id>\manifest.json` and per-lab JSON files. Use `scripts\build_gpu_blog.py` as documented in the README to rebuild the narrative for your own evidence.

Raw Criteo data, real-data-trained weights, complete request fixtures, vector indexes, and feedback databases must be regenerated locally. The repository intentionally does not distribute them. Rerunning can produce different weights and timing results.

## Limitations and data terms

Resident inference excludes input transfer, preprocessing, networking, and queues. Its throughput must not be substituted for HTTP capacity. One batch-64 HTTP request contains 64 scored examples; resident batch 4,096 is not a supported HTTP request.

Timely fractions count offered work, including admission drops and failures. Successful-response p99 alone does not describe availability. Local load trials do not establish production p99 or fleet-scale performance.

No TensorRT, Triton, Kafka broker, Azure operation, multi-node network, live advertising traffic, or causal revenue experiment was executed in this recorded run.

Criteo supplied historical click labels, not conversion labels. The attributed examples and data-derived adaptations retain the original [Criteo release terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) restrictions.
