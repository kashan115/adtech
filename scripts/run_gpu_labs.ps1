param(
    [string]$RunId = ("rtx4090-" + (Get-Date -Format "yyyyMMdd-HHmmss")),
    [switch]$SkipDownload,
    [switch]$SkipTraining,
    [switch]$SkipPrepare,
    [switch]$InferenceSweep
)

$ErrorActionPreference = "Stop"
if ($RunId -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]*$') {
    throw "RunId must be a single directory name containing letters, digits, _ or -."
}
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Create .venv and install the documented GPU dependencies first." }
$data = ".\data\criteo-$RunId"
$root = ".\artifacts\$RunId"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:OPENBLAS_NUM_THREADS = "4"
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null

function Invoke-Lab {
    param([string]$Name, [string[]]$Arguments)
    Write-Host "`n=== $Name ==="
    & $python @Arguments 2>&1 | Tee-Object -FilePath "$root\logs\$Name.log"
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE. Inspect its log." }
}

Invoke-Lab "cuda-check" @("-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(8,device='cuda').sum().item())")
if (-not $SkipDownload) {
    Invoke-Lab "download" @("-m", "adtech_lab.criteo_experiment", "download", "--rows", "100000", "--output", $data)
}
if (-not $SkipTraining) {
    foreach ($device in @("cpu", "cuda")) {
        Invoke-Lab "training-$device" @(
            "-m", "adtech_lab.criteo_experiment", "run", "--data", $data,
            "--output", "$root\training-$device", "--device", $device,
            "--buckets", "4096", "--embedding-dim", "16", "--epochs", "5",
            "--batch-size", "512", "--threads", "4", "--iterations", "1000",
            "--warmup", "100", "--seed", "42"
        )
    }
}
foreach ($device in @("cpu", "cuda")) {
    # Identical CPU-trained weights isolate inference placement from training differences.
    $common = @("-m", "adtech_lab.real_data_labs", "--data", $data,
        "--training", "$root\training-cpu", "--output", "$root\$device", "--device", $device)
    if (-not $SkipPrepare) {
        Invoke-Lab "$device-prepare" ($common + @("--stage", "prepare"))
    }
    Invoke-Lab "$device-serve" ($common + @("--stage", "serve", "--onnx-provider", $device, "--base-port", "19380"))
    Invoke-Lab "$device-distribute" ($common + @("--stage", "distribute", "--base-port", "19380"))
    Invoke-Lab "$device-design" ($common + @("--stage", "design"))
}
if ($InferenceSweep) {
    Invoke-Lab "inference-sweep" @("-m", "adtech_lab.inference_sweep",
        "--training", "$root\training-cpu", "--data", "$data\train.txt",
        "--output", "$root\inference-sweep")
}
Invoke-Lab "publish" @(".\scripts\publish_gpu_evidence.py", "--root", $root, "--output", ".\recordings\$RunId")
& $python -m pip freeze | Set-Content -Encoding ascii "$root\requirements-freeze.txt"
Write-Host "Completed: $root and .\recordings\$RunId"
