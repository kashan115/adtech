# Lab 5: PyTorch -> ONNX -> TensorRT -> Triton

**Completed GPU follow-up:** [CPU/RTX 4090 serving and larger-workload comparisons](../../recordings/rtx4090-20261204/README.md).
This includes actual CUDA PyTorch and ONNX execution, plus bounded HTTP load.
TensorRT and Triton remain unexecuted.

**Historical CPU real-data track:** [real-record serving at batches 1/8/32/64](../../real-data-labs-walkthrough.html#lab5).
This track serves the real-trained logistic checkpoint, not the historical MLP
below. Real held-out rows drive PyTorch/ONNX CPU probability-forward comparisons
and four loopback HTTP runs, each at 40 offered requests/s for ten seconds.
Responses are checked against the same checkpoint. No GPU, TensorRT engine or
Triton server was run in that historical recording.
[Historical local commands](../REAL-DATA-LOCAL.md).

**Goal:** compare model and HTTP performance at batches **1, 8, 32, 64**, check
numerical parity, and understand the cost of batching and the serving boundary.

## Recorded CPU workshop

Open [the Lab 5 CPU walkthrough](../../lab5-cpu-walkthrough.html) for the office
desktop experiment, complete sample input/output, and step-by-step replay.
The saved run is under `artifacts\lab5-cpu-office-20261009`.

This run reuses Lab 1's **trained synthetic-data MLP**, without retraining.
Labs 3 and 4's logistic ranking/auction evidence is unchanged. The run includes
single-thread FP32 PyTorch and ONNX Runtime CPU timings, numerical agreement,
and an actual loopback PyTorch HTTP run: batches 1/8/32/64, ten seconds each,
100 offered **requests**/second, client concurrency 16, and a 100-ms SLO.
That fixed rate is not a maximum-capacity test; batch 64 offers 64 times as many
examples as batch 1. Payloads are preassembled, so batch-formation wait is not
measured. Model-only timing excludes raw feature preprocessing and HTTP.

The measured server was stopped. From the project root, restart it with:

```powershell
$run = '.\artifacts\lab5-cpu-office-20261009'
.\.venv\Scripts\adlab.exe serve --checkpoint "$run\checkpoint\ctr_mlp_cpu.pt" --host 127.0.0.1 --port 8015 --device cpu --threads 1 --max-queue 32 --timeout-ms 1000
```

In a second terminal at the project root:

```powershell
$run = '.\artifacts\lab5-cpu-office-20261009'
Invoke-RestMethod http://127.0.0.1:8015/ready
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8015/predict -ContentType 'application/json' -InFile "$run\requests\batch-1.json"
Invoke-RestMethod http://127.0.0.1:8015/metrics
```

Stop the server with Ctrl+C. To rerun the complete CPU experiment, use a **fresh**
output folder; the runner refuses to overwrite recorded results. The existing
environment has the `serve`, `export`, and `metrics` extras.

```powershell
$out = ".\artifacts\lab5-cpu-rerun-$(Get-Date -Format yyyyMMdd-HHmmss)"
.\.venv\Scripts\python.exe .\artifacts\lab5-cpu-office-20261009\run_cpu_serving.py --output $out
```

The runner owns and stops its loopback server, checks the served checkpoint
against local/ONNX predictions, saves schema-rejection examples, and captures
server RSS snapshots (not peak memory). Its controlled ORT session uses one
intra-op thread, one inter-op thread, and `CPUExecutionProvider`.
`analysis.json`, `cpu-benchmarks.json`, and `torch-http.json` preserve the
boundaries, settings, and results. `models\export.json` explicitly records
**TensorRT NOT BUILT** and **Triton NOT STARTED**.

The generic commands below are a separate fresh-start/GPU curriculum. Their
default artifact paths differ from this recorded run. Do not overwrite the
recorded CPU evidence when preparing a later GPU experiment.

## Additional linked CPU replay (2026-10-10 UTC)

The separate [Lab 5 replay report](../../artifacts/lab5-cpu-replay-20261009/analysis.json)
serves the recent Lab 1 synthetic MLP checkpoint (SHA256 recorded in the report).
The driver and detailed per-batch evidence are in
`artifacts\lab5-cpu-replay-20261009`; the original office workshop above is
unchanged. ONNX Runtime CPU parity, HTTP prediction parity, valid export inputs,
schema rejection, and outcome accounting all passed.

| Batch size | Successful / offered HTTP requests | Successful-request p99 |
| --- | ---: | ---: |
| 1 | 1,000 / 1,000 | 43.46 ms |
| 8 | 1,000 / 1,000 | 28.53 ms |
| 32 | 1,000 / 1,000 | 31.36 ms |
| 64 | 1,000 / 1,000 | 30.41 ms |

Traffic was fixed at 100 offered **requests**/second for each batch, not a
maximum-throughput sweep; larger batches contain more examples per request.
The owned loopback server was stopped after the run. TensorRT was **not built**,
Triton was **not started**, and no GPU measurements were made. These timings
should not be compared as controlled hardware/software benchmarks with the
earlier office recording.

## PyTorch HTTP baseline

```powershell
python -m pip install -e ".[serve,export]"
adlab train --synthetic --models mlp
adlab serve --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --device cpu --port 8000
```

In a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready
adlab load --urls http://127.0.0.1:8000 --batch-sizes 1 8 32 64 --duration 30 --rate 50 --output .\artifacts\torch-http.json
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

The service loads a trained checkpoint once, warms it, uses a bounded FIFO, and
returns queue/service timing. `/health` means the process is alive; `/ready`
checks the inference loop. Queue overflow returns 429, model failures 503, and
deadline expiration 504. Pending expired work is skipped, but cancellation cannot
preempt an already-running CUDA kernel. There is one inference loop per process.
PyTorch requests use client-supplied batches; this service has no dynamic batcher.

Use a CUDA PyTorch installation and `--device cuda` for the 4090 baseline. Stop
the server with Ctrl+C before reusing its port. The optional CPU container is:

```powershell
docker compose --profile serve up --build -d --wait
docker compose --profile serve stop worker
```

## Export and local parity

```powershell
adlab export --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt
```

This creates `artifacts\models\ctr_onnx\1\model.onnx`, ONNX and TensorRT Triton
configurations, preprocessing metadata, and **valid binary benchmark inputs** in
`artifacts\benchmark-inputs`. It runs ONNX Runtime CPU parity at the four batch
sizes, failing on numerical disagreement. Export does not build a TensorRT
engine, start Triton, or claim GPU results.

The model accepts normalized FP32 `dense[B,13]` and INT64
`categorical[B,26]`; the output is FP32 `probabilities[B,1]`. Category IDs must stay
inside the checkpoint's hash range. **Do not benchmark embedding gathers with
arbitrary trtexec random integers.**

## TensorRT build and measurement (GPU machine only)

Use Linux NVIDIA containers via Docker Desktop/WSL2 on a supported Windows GPU
setup, or a Linux GPU host. Match the target GPU, OS, TensorRT and CUDA versions
between builder and Triton. Engines are not generally portable across them.
The compose default is Triton `25.08-py3`; review its
[driver/runtime requirements](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-25-08.html).
Use compatible released images and confirm the actual TensorRT versions, not just
similar tag names. Set `TRITON_IMAGE` to override the server image if needed.

The following PowerShell commands run Linux `trtexec` **inside** its GPU container;
paths passed to the container are Linux paths:

```powershell
$mount = "type=bind,source=$((Resolve-Path .\artifacts).Path),target=/artifacts"
$builder = "nvcr.io/nvidia/tensorrt:25.08-py3"
docker run --rm --gpus all --mount $mount $builder trtexec --onnx=/artifacts/models/ctr_onnx/1/model.onnx --saveEngine=/artifacts/models/ctr_trt/1/model.plan --minShapes=dense:1x13,categorical:1x26 --optShapes=dense:32x13,categorical:32x26 --maxShapes=dense:64x13,categorical:64x26 --fp16 --skipInference
if ($LASTEXITCODE -ne 0) { throw "TensorRT engine build failed" }
foreach ($batch in 1, 8, 32, 64) {
    docker run --rm --gpus all --mount $mount $builder trtexec --loadEngine=/artifacts/models/ctr_trt/1/model.plan "--shapes=dense:${batch}x13,categorical:${batch}x26" "--loadInputs=dense:/artifacts/benchmark-inputs/batch-${batch}/dense.bin,categorical:/artifacts/benchmark-inputs/batch-${batch}/categorical.bin" --warmUp=1000 --duration=15 "--exportTimes=/artifacts/trtexec-batch-${batch}.json"
    if ($LASTEXITCODE -ne 0) { throw "TensorRT benchmark failed for batch $batch" }
}
```

Export refuses to replace a checkpoint beside an existing TensorRT engine:
use a versioned output directory or explicitly remove the stale engine first.
For newer TensorRT
releases, check `trtexec --help`: precision workflows can differ. The FP16 flag
allows lower-precision internal operations; I/O stays as declared in ONNX.
If an operator is unsupported, investigate the parser error; never report a
failed conversion as a working TensorRT model.

## Triton and parity

```powershell
$env:TRITON_MODEL = "ctr_trt"
docker compose --profile triton up -d
Invoke-RestMethod http://127.0.0.1:8000/v2/health/ready
adlab parity --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --model ctr_trt
adlab load --protocol triton --model ctr_trt --checkpoint .\artifacts\checkpoints\ctr_mlp_cpu.pt --batch-sizes 1 8 32 64 --duration 30 --rate 50 --output .\artifacts\triton-http.json
docker compose --profile triton stop triton
```

Alternatively, load `ctr_onnx` to exercise the ONNX Runtime backend; its generated
instance is **CPU**, not a claimed GPU optimization. Explicit model control loads
only the chosen model and ignores the unbuilt TensorRT model.

The Triton configuration enables preferred batches 8/32/64, a 200-microsecond
maximum batching delay, and a queue bound. Re-export with `--queue-delay-us -1`
to disable dynamic batching or choose other delays and reload the model.

## Compare fairly

Record precision, batch size, successful request/example QPS, p50/p95/p99,
timeouts/rejections, process/GPU memory, and power/cost. Triton requests here use
preprocessed inputs; PyTorch HTTP includes server preprocessing. They are
different boundaries. Resident-forward timings in Lab 1 are different again.
Use consistent end-to-end feature preparation when claiming a production win.

Triton metrics are on port 8002; the load generator's `/metrics` JSON sampler is
for the PyTorch service only. Use Triton queue-duration, request-duration, and
inference metrics separately. For trustworthy p99 use enough samples, warm
steady-state traffic, repeated runs, and a load generator that is not saturated.
Ninety-percent GPU utilization is not evidence that requests meet deadlines.

References: [trtexec](https://github.com/NVIDIA/TensorRT/tree/main/samples/trtexec),
[Triton configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html).
