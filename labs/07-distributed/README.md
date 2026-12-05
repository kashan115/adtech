# Lab 7: multiple workers and failure behavior

**Completed GPU follow-up:** [CPU/RTX 4090 worker scenarios](../../recordings/rtx4090-20261204/README.md).
Both device paths have actual failure/cleanup evidence. Two CUDA workers still
share one physical GPU; this is not multi-node or multi-GPU capacity evidence.

**Historical CPU real-data track:** [eight real-record worker scenarios](../../real-data-labs-walkthrough.html#lab7).
The real-trained logistic checkpoint and the same held-out batch-1 record drive
one/two-worker, overload, slow-worker and terminated-worker comparisons.
These are 15-second same-host CPU demonstrations, not a capacity certification,
multi-node experiment or GPU benchmark. Requests, prediction parity, sampled
queues, fault timing and owned-process cleanup are recorded.
[Historical local commands](../REAL-DATA-LOCAL.md).

**Goal:** compare QPS, p99, queue depth, error rates, and SLO goodput with multiple
independent inference processes, including a slow-but-alive process and a failure.

Requires a trained checkpoint and `.[serve]`, including `psutil` for process
ownership. This command starts only its own workers, confirms readiness from an
owned launcher or descendant interpreter, runs bounded traffic, then stops owned
process trees in a `finally` block. The final report is written after successful
cleanup. It does not terminate unrelated processes or leave a server running.
This matters on Windows, where a venv launcher and serving interpreter can have
different PIDs.

## Completed office CPU experiment

Open [the Lab 7 walkthrough](../../lab7-cpu-walkthrough.html) for complete input,
response, console output, commands, and eight measured comparisons. Evidence and
the rerunnable driver are in `artifacts\lab7-cpu-office-20261009`.

The recording reused Lab 5's unchanged trained MLP, with batch 1, one intra-op
thread per worker, queue capacity 32, client concurrency 64, 500-ms server wait,
0.5-second HTTPX timeout, and a 100-ms latency target. Each scenario offered traffic
for 20 seconds; all eight totaled 36,000 offered requests.

| Comparison | On-time offered requests | Important result |
| --- | --- | --- |
| One / two healthy workers at 100 req/s | 99.85% / 100.00% | Two-worker successful p99: 28.01 ms; not a maximum-capacity result |
| One / two workers at 600 offered req/s | 0.0167% / 0% | Most arrivals dropped at client admission; combined path overloaded |
| 200-ms slow worker, round-robin / least-loaded | 49.95% / 94.65% | Successful p99 increased from 38.12 to 427.69 ms while useful delivery improved |
| Termination at second 8, circuit disabled / enabled | 69.80% / 94.15% | Failed requests fell from 600 to 112; no worker restart or failback |

Both slow runs disabled circuit breaking to isolate routing. Both termination
runs used round-robin to isolate the breaker. The chosen teaching target was at
least 99% of offered requests successful within 100 ms; the stress/fault runs did
not meet it. One short trial per scenario is not a statistical capacity study.
The client and workers shared one Windows desktop. No GPU, multi-node deployment,
online-feature integration, or retraining was performed.

## Additional linked CPU replay (2026-10-10 UTC)

Using the [Lab 5 replay checkpoint](../../artifacts/lab5-cpu-replay-20261009/analysis.json),
four separate 10-second, 80-offered-request/s experiments used batch 1,
100-ms SLO, client concurrency 32 and same-host CPU workers. See the
[one-worker](../../artifacts/lab7-cpu-replay-20261009/one/distributed.json),
[two-worker](../../artifacts/lab7-cpu-replay-20261009/two/distributed.json),
[slow-worker](../../artifacts/lab7-cpu-replay-20261009/slow/distributed.json)
and [terminated-worker](../../artifacts/lab7-cpu-replay-20261009/failed/distributed.json)
reports for settings, response samples, queue observations, and cleanup evidence.

| Scenario | Successful / offered | Successful p99 | Successful within 100 ms |
| --- | ---: | ---: | ---: |
| One healthy worker | 800 / 800 | 30.80 ms | 800 / 800 |
| Two healthy workers | 800 / 800 | 38.52 ms | 798 / 800 |
| One slow worker | 794 / 800 | 420.25 ms | 749 / 800 |
| Terminate worker 0 after 4 seconds | 753 / 800 | 106.23 ms | 744 / 800 |

The slow scenario had four client timeouts and two HTTP 504s. The terminated
scenario had 46 client timeouts and one transport error; its circuit breaker
opened 15 times for the failed endpoint, and the healthy worker handled 593
requests. The 15 opens are not 15 distinct outages. All four reports confirm
that owned process trees stopped; none shows automatic worker restart. The
termination scenario's **successful-only** p99 conceals the 47 failed requests.
These short smoke runs do not establish maximum capacity or GPU/multi-node
reliability. Focused distributed and capacity/CLI tests: 43 passed.

## General CLI examples

```powershell
adlab distributed --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --workers 1 --duration 30 --rate 100 --output .\artifacts\one-worker
adlab distributed --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --workers 2 --duration 30 --rate 100 --output .\artifacts\two-workers
adlab distributed --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --workers 2 --slow-worker-ms 250 --timeout 0.15 --slo-ms 100 --duration 30 --rate 100 --output .\artifacts\slow-worker
adlab distributed --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --workers 2 --kill-worker-after 10 --duration 30 --rate 100 --output .\artifacts\failed-worker
```

Use `--base-port` if 8100/8101 are occupied. The default is CPU; `--device cuda`
puts each process on the **same default GPU**, not magically on separate nodes.
Replicas share memory bandwidth and GPU capacity, so scaling may be sublinear.

For manually launched workers or separate hosts on a trusted private network:

```powershell
adlab load --urls http://127.0.0.1:8000 http://127.0.0.1:8001 --batch-sizes 1 --policy round-robin --duration 30 --rate 100
```

## Measurement and resilience

The load generator schedules **fixed-rate open-loop arrivals**; it does not reduce
offered traffic because the server is slow. The admission bound limits active
client tasks. Local admission drops and open-circuit drops count against overall
availability rather than disappearing from the denominator.

Latency is measured from scheduled arrival through response/error, including
client scheduling lag. Reports separate successful latency, attempted HTTP
latency, error/drop counts, and successful requests within the SLO divided by
offered requests. Quantiles do not treat immediate local drops as fast successes.
Goodput uses the full arrival window plus drain time.

`--policy least-loaded` chooses the lowest client-observed inflight count, with
rotated tie breaking. After `--circuit-failures 3` consecutive failures, an endpoint
is quarantined for two seconds. `--circuit-failures 0` disables this protection
for a baseline. This is an educational client-side load balancer, not a production
gateway, service mesh, half-open circuit implementation, or adaptive scheduler.

Queue depths are sampled roughly every 100 ms, with monitoring delay when nodes
are unavailable. Metrics report inflight work, queue bound, rejections, timeouts,
and lifetime queue peaks. Sampled depth can miss short spikes; lifetime maxima
may include earlier runs. HTTP timeout and admission choices materially affect
your results; record them with the hardware and request batch size.

The report includes `successful_requests_within_slo`, a first validated successful
`response_samples` body per worker, actual `fault_injection` callback time,
`worker_lifecycle` readiness and before/after metrics, and `cleanup` evidence.
`model_version` is only a filename; the recorded experiment driver separately
pins the checkpoint's SHA256 and compares each worker's saved sample prediction.
Snapshots of server RSS are not peak memory or GPU memory.

The client's scheduled-arrival latency can exceed the HTTP timeout: dispatch may
already be late, HTTPX timeouts apply to operations, and the server's deadline
starts after parsing. A client timeout does not guarantee inference stopped.
Server completion/deadline counters can overlap client outcomes; do not add them
as independent successful or failed requests.

Circuit open counters can increment again for already-inflight failures and
extend cooldown. They are not a count of distinct outages. The breaker neither
retries lost requests nor restarts a worker, and it has no single-probe half-open
state. Final metrics from a terminated worker are unavailable, not zero.

## Exercises

1. Sweep offered rate until p99 breaches the SLO or errors rise. Capacity is
   **SLO-compliant successful QPS**, not maximum throughput at unlimited queues.
2. Compare round-robin versus least-loaded with a slow node. A slow-but-alive node
   may pass health probes while producing queue buildup, expired work and tail
   amplification. Observe both readiness and request outcomes.
3. Kill one worker and measure lost throughput, open circuits, remaining headroom,
   and recovery behavior. Repeat enough times to characterize variation.
4. Add explicit deadlines across retrieval/features/ranking, queue-aware routing,
   isolation and shedding. Bound any retry policy by the original deadline; avoid
   blindly duplicating GPU work or creating retry storms.

This is a **same-machine process experiment**. Multi-node GPU sharding, network
collectives, remote embedding fetches, and RDMA are not implemented. For
recommendation systems, moving embedding vectors or all-to-all sharded features
can dominate compute; a 4090 has no NVLink and is not equivalent to a datacenter
multi-GPU topology.
