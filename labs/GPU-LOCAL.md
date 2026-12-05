# CPU / CUDA Local Reproduction

This guide reproduces the eight local labs and the larger-batch inference and HTTP load comparisons. The [experiment report](../recordings/rtx4090-20261204/README.md) contains the published findings; the [repository README](../README.md) summarizes scope and limitations.

## Requirements

Use Windows, Python 3.11 or 3.12, an NVIDIA CUDA-capable GPU, and its compatible driver. The recorded host used Python 3.12.4, an RTX 4090 with approximately 24 GiB VRAM, and NVIDIA driver 610.88. These are tested reference conditions, not a guarantee for every machine or GPU.

The lightweight demo in the repository README does not require these optional dependencies or a dataset download.

## Environment setup

Run from the repository root in PowerShell:

```powershell
nvidia-smi
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[ml,retrieval,serve,export-gpu,dev]" "numpy==2.2.6" "faiss-cpu==1.12.0" "onnxruntime-gpu==1.20.2"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(8,device='cuda').sum().item())"
```

The final command executes actual CUDA work. A driver listing alone does not establish that PyTorch can use the GPU. The PyTorch wheel includes its matching CUDA runtime; the recorded recipe did not require a separate CUDA Toolkit installation.

Do not install `export` and `export-gpu` together. They select CPU and GPU ONNX Runtime distributions sharing the same import namespace. If switching, uninstall the other runtime distribution first. The GPU distribution supports both CPU and CUDA execution.

The pinned combination resolved native-library failures observed with other versions on the recorded Windows host. It is not a diagnosis of every upstream release or a claim that those versions fail everywhere. The [package snapshot](../recordings/rtx4090-20261204/requirements-windows-gpu.txt) records the prepared environment.

## Dataset terms and execution

Review [Criteo's original release terms](https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/) and [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) before downloading. The data-derived examples retain attribution, noncommercial, and share-alike restrictions. The sample is a consecutive prefix, not a random population sample.

Run one fresh, named experiment:

```powershell
$run = "rtx4090-" + (Get-Date -Format "yyyyMMdd-HHmmss")
.\scripts\run_gpu_labs.ps1 -RunId $run -InferenceSweep
```

The runner downloads 100,000 labeled rows, trains all three models on CPU and CUDA, and executes the eight lab stages. Inference comparisons reuse identical CPU-trained weights on both devices. The optional sweep measures resident batches 1/8/32/64/256/1024/4096 and MLP HTTP batches 1/64 at offered rates 40/160/640 requests per second.

The bounded downloader can transfer substantially more compressed data than it retains because it must stream past the archive's unlabeled test member. The recorded transfer was approximately 516 MiB for a 23.20 MiB prefix, with a 1 GiB compressed-transfer cap. It verifies the retained prefix hash, not the complete archive MD5 or final gzip CRC.

The runner checks readiness for its local workers and stops owned processes after the experiments. Keep the loopback ports used by the runner, including 19380 and 19480, available. Do not expose the unauthenticated lab services publicly.

## Outputs and validation

| Location | Contents |
| --- | --- |
| `data\criteo-<run-id>` | Local raw rows and source receipt; not published |
| `artifacts\<run-id>` | Local checkpoints, complete fixtures, phase reports, sweep results, and logs |
| `recordings\<run-id>` | Scoped input/output evidence, training comparison, and checksum manifest |

Inspect the publication and run the checks:

```powershell
Get-Content ".\recordings\$run\manifest.json"
Get-Content ".\recordings\$run\training-comparison.csv"
Get-Content ".\recordings\$run\inference-sweep\outputs.json"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

Use a new run identifier for every independent experiment. `-SkipDownload`, `-SkipTraining`, and `-SkipPrepare` are for deliberately reusing compatible local inputs from that same run, not for substituting missing data or silently falling back to synthetic inputs.

Raw rows, trained real-data weights, full prediction CSVs, complete request fixtures, vector indexes, and SQLite feedback databases remain local. The publisher records aggregates, provenance, limited attributed feature examples, and model outputs. New runs can produce different weights and timings.

## Interpretation boundaries

Resident results measure float32 probability forward work on resident tensors plus CUDA synchronization, excluding input transfers, feature preparation, networking, and queues. The HTTP contract caps request batches at 64; resident batch 4,096 is not a supported HTTP request.

Requests per second are not examples per second. Read offered timely fraction, errors, and goodput beside successful-only p99. Three short resident trials and finite offered HTTP rates are not certified saturation measurements or production confidence intervals.

FAISS search, auctions, and SQLite remain CPU work. Two CUDA workers on this host share one physical GPU. No TensorRT, Triton, Kafka broker, Azure operation, multi-node network, or live advertising exchange is implied.
