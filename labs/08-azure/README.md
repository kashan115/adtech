# Lab 8: map the platform to Azure

**Current real-data track:** [local architecture and arithmetic only](../../real-data-labs-walkthrough.html#lab8).
The worksheet now references actual Lab 7 timely goodput and the observed Criteo
sample click rate. Replica scaling, event size and prices remain assumptions.
The separate GPU calculator still uses hypothetical GPU throughput, not inferred
CPU-to-GPU performance. **No Azure login, API call, resource creation or deployment.**
[Local rerun commands](../REAL-DATA-LOCAL.md).

**Goal:** produce a deployment design and capacity/cost worksheet, not provision
cloud resources. No subscription, region, quota, price, or GPU SKU is assumed.
There is intentionally no `azd up`, Terraform apply, or executable Azure IaC here.

## Completed local workshop

Open [the Lab 8 HTML walkthrough](../../lab8-azure-walkthrough.html) for full inputs,
outputs, service/network diagrams, measured-CPU-versus-hypothetical-GPU boundaries,
failure domains, streaming/training design, observability and deployment gates.
Recorded files are under `artifacts\lab8-local-office-20261009`.

Ten actual calculator executions use **hypothetical**, not benchmarked, GPU rates
and USD prices. The baseline yields 8 active + 1 reserve = 9 GPU equivalents,
$32/hour and $0.8889 per million successes at 10,000 successful requests/s.
Keeping the same fleet but averaging 1,000 successes/s raises that to $8.8889.
A separate six-case failure-domain worksheet shows why one spare GPU is not a
four-GPU node or a zone reserve: whole four-GPU nodes require three nodes/twelve
GPUs in the illustrative one-node-loss case.

Six invalid CLI inputs were rejected with no capacity report. The runner also
records candidate/model/HTTP units and event/retention arithmetic, preserves
previous Lab 7 evidence, and refuses to overwrite a populated output directory.
The CLI reports cost per successful request; the runner separately derives cost
per on-time request. Neither calculates latency or verifies the supplied capacity.

From the project root, rerun into a fresh directory:

```powershell
$output = Join-Path 'artifacts' ('lab8-repeat-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe .\artifacts\lab8-local-office-20261009\run_capacity_design.py --output $output
```

No Azure authentication, quota or regional-availability query, price quote,
resource creation, GPU execution, training, or deployment validation was performed.

## Additional offline replay (2026-10-10 UTC)

The existing local calculator driver was rerun into
[a new Lab 8 worksheet](../../artifacts/lab8-local-replay-20261009/analysis.json)
without overwriting the office workshop. It completed 10 valid scenarios,
rejected 6 invalid CLI inputs, and checked 6 failure-domain cases. Its
illustrative baseline assumes **10,000 request/s target**, **2,000 request/s
per GPU**, 70% usable capacity, one spare GPU, **$3/GPU-hour** and **$5/hour**
for other costs. Local arithmetic yields 8 active + 1 spare = 9 GPU
equivalents, $32/hour, and $0.8889 per million successful requests. These
GPU rates and prices are **hypotheses, not measured throughput or Azure quotes**;
the CPU worker reports are only prior evidence, not inputs that validate the
GPU sizing. The worksheet records `azure_authenticated: false`,
`azure_resources_created: 0`, `gpu_used: false`, and no inference servers.

To replay locally, rerun the driver above with a *new* output folder. Actual
Azure sizing still requires a chosen SKU/region, available quota, real pricing,
GPU benchmarks at the production request shape and SLO, failure-domain design,
and explicit approval before any provisioning. No Azure resources were made
for this lab.

## Architecture

```text
User -> Publisher -> SSP -> Exchange
                              |
                  DSP request gateways (CPU)
                              |
                  Eligibility -> Retrieval
                              |
                  Online features -> Ranking (GPU or CPU)
                              |
                             Bid
                              |
                 Exchange auction -> Winner -> User
                                               |
                                        Events / clicks
                                               |
                                         Event Hubs
                                  +------------+-------------+
                                  |                          |
                           Materializer                   ADLS Gen2
                                  |                          |
                         Online feature store       Point-in-time datasets
                                  |                          |
                                  |                     GPU training
                                  |                          |
                                  |                    Model registry
                                  |                          |
                                  +------> Model inference <-+
```

The repository implements local components of one DSP-like path and a toy auction.
It does not implement the publisher, SSP, exchange network, OpenRTB transport,
or independent competing DSP businesses.

| Component | Azure mapping | Main design consideration |
| --- | --- | --- |
| DSP gateway, eligibility, auction | CPU AKS pool; Container Apps is an alternative | Regional request deadlines, admission, deterministic policy |
| Retrieval | CPU/memory-optimized AKS/VM workers with FAISS snapshots | RAM, index refresh, sharding, recall/latency tradeoff |
| GPU inference | GPU-enabled AKS pool running Triton; Azure ML online endpoints are an alternative | SKU/region support, batching, HBM/VRAM, queue time, min replicas |
| Networking | VNet/subnets, NSGs, private endpoints/DNS, regional load balancing | Keep feature/retrieval/ranking paths nearby; measure cross-zone/region costs |
| Object/model storage | Blob Storage / ADLS Gen2 | Versioned models/indexes, immutable datasets, lifecycle policies |
| Feedback stream | Event Hubs Kafka-compatible endpoint | Partition keys, supported tier/features, retention, lag, auth |
| Stream consumers | AKS/Container Apps workers or a managed stream processor | Event time, replay, deduplication, atomic feature updates |
| Online features | Azure Managed Redis; Cosmos DB can provide a durable backing store | Freshness, TTL, missing-value policy, key/version consistency |
| Training and registry | Azure Machine Learning jobs, GPU compute and model registry | Reproducibility, point-in-time labels, evaluation and rollback |
| Container images | Azure Container Registry | Immutable digests, vulnerability scanning, controlled promotion |
| Monitoring | Azure Monitor, Application Insights, Log Analytics; managed Prometheus/Grafana | p99, availability, queue depth, stream lag, calibration and cost |
| Identity and secrets | Managed identities/workload identity, least-privilege RBAC, Key Vault | No credentials in images, notebooks, repos or benchmark reports |

Use current [AKS GPU guidance](https://learn.microsoft.com/en-us/azure/aks/use-nvidia-gpu)
to choose managed GPU node pools or an explicitly managed driver/device-plugin
stack. Do not assume node images, supported VM families, regional capacity, or
quotas match an example from another time or subscription.
The [managed GPU node-pool page](https://learn.microsoft.com/en-us/azure/aks/aks-managed-gpu-nodes)
was marked **preview** when reviewed on 2026-10-10 UTC. Honor production preview
policy and recheck support status; do not infer production readiness from an
overview recommendation or install a duplicate GPU software stack.

[Event Hubs Kafka support](https://learn.microsoft.com/en-us/azure/event-hubs/azure-event-hubs-apache-kafka-overview)
is available in supported Standard/Premium/Dedicated tiers, not Basic. Compatibility
does not guarantee every Kafka API/feature. Replace local plaintext transport with
the service's supported TLS/authentication configuration; test producer/consumer
semantics and partition/consumer behavior.
Transactions between Event Hubs, an external durable store and Redis are not
automatically atomic. Use partition-aware durable deduplication, versioned feature
updates and a repair/outbox strategy; checkpoint only after the durable commit.

[Azure Managed Redis](https://learn.microsoft.com/en-us/azure/redis/overview)
provides a managed low-latency store. SQLite is only this project's single-machine
teaching implementation, not a distributed production feature store.

## Capacity and economics

Use measured per-GPU **request** QPS at your SLO, with the same candidate count,
batching, model precision, feature path and hardware as the planned workload.

```text
usablePerGPU = measuredSLOCompliantQPS * usableCapacityFraction
activeGPUs = ceil(peakRequestQPS / usablePerGPU)
provisionedGPUs = activeGPUs + failureReserveGPUs
hourlyTotalUSD = provisionedGPUs * GPUHourlyUSD + otherHourlyUSD
USDPerMillionSuccessfulRequests = hourlyTotalUSD * 1,000,000
                                 / (successfulRequestQPS * 3,600)
```

Illustrative arithmetic only (the following are **not Azure price quotations or
4090 benchmark results**):

```powershell
adlab capacity --target-qps 10000 --qps-per-gpu 2000 --headroom 0.7 --failures 1 --gpu-hourly-cost 3 --other-hourly-cost 5 --successful-qps 10000
```

Here `0.7` means use 70% of measured SLO-compliant capacity. A 100-candidate ranking
request is not equivalent to one model example. If independent batch-64 calls
serve a 100-candidate opportunity, both calls and their queueing affect capacity;
cross-request batching changes this arithmetic and must be measured.

Include CPU hosts, standby nodes, storage, streaming, networking/egress, monitoring,
idle time, and training as appropriate to your accounting boundary. Use successful
requests in the cost denominator, and track SLO goodput separately. Linear scaling
is an assumption to validate. A node outage can remove multiple GPUs at once.
`headroom=0.7` means 70% usable capacity, not 70% idle. The peak target sizes the
fleet; successful QPS is the average delivered rate over the matched cost interval.
Bill whole VM/service units, not only the GPUs that currently run the model.

## Before any real deployment

1. Select an authorized subscription, region, budget, data residency boundary,
   expected request rate, and explicit end-to-end latency/availability SLOs.
2. Check VM-family/vCPU/GPU quota, actual regional SKU/capacity availability, and
   pricing. A local RTX 4090 result is not a guaranteed Azure GPU performance result.
3. Create least-privilege identities, private networking, TLS, controlled egress,
   image policies, and data retention/deletion/consent rules.
4. Generate and review IaC separately, validate it, and obtain deployment approval.
   Add health/readiness, bounded queues, resource limits, disruption budgets, and
   overload-aware autoscaling; keep inference and training resource pools separate.
5. Load test at peak with node loss and slow-node faults. Canary model and feature
   changes together with schema/version checks and a tested rollback path.

## Operational dashboard exercise

Track request p50/p95/p99, per-stage deadlines, SLO goodput, no-fill rate,
errors/drops, GPU memory/bandwidth/utilization, worker queue depth, feature age,
missing-feature rate, event lag, label delay, calibration, business lift, and
cost per million. Percent GPU busy alone does not explain memory stalls,
missed deadlines, unnecessary work, or business value.

**Key principle:** retrieval, ranking, serving, feedback and economics form one
system. The best model is the one that improves measured business outcomes within
the system's latency, reliability, privacy, and cost constraints.
