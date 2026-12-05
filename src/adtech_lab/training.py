from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adtech_lab.common import binary_metrics, environment, latency_summary, write_json
from adtech_lab.data import Dataset, Preprocessor
from adtech_lab.models import make_model, resolve_device, synchronize


def benchmark_model(
    model: nn.Module,
    dense: np.ndarray,
    categorical: np.ndarray,
    device: torch.device,
    batches: list[int],
    iterations: int,
    warmup: int,
) -> list[dict]:
    if iterations < 1 or warmup < 0 or not batches or min(batches) < 1:
        raise ValueError("Require positive batch sizes/iterations and non-negative warmup")
    model.eval()
    measurements = []
    with torch.inference_mode():
        for batch_size in batches:
            indices = np.arange(batch_size) % len(dense)
            inputs = (
                torch.from_numpy(dense[indices]).to(device),
                torch.from_numpy(categorical[indices]).to(device),
            )
            for _ in range(warmup):
                model(*inputs)
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            seconds = []
            started = time.perf_counter()
            for _ in range(iterations):
                before = time.perf_counter()
                model(*inputs)
                synchronize(device)
                seconds.append(time.perf_counter() - before)
            elapsed = time.perf_counter() - started
            measurements.append(
                {
                    "batch_size": batch_size,
                    **latency_summary(seconds),
                    "batches_per_second": iterations / elapsed,
                    "examples_per_second": iterations * batch_size / elapsed,
                    "cuda_peak_allocated_bytes": (
                        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                    ),
                    "boundary": "resident tensors; model forward and device synchronization only",
                }
            )
    return measurements


def train_comparison(
    dataset: Dataset,
    output_dir: str | Path,
    *,
    buckets: int = 1024,
    models: tuple[str, ...] = ("logistic", "mlp", "dlrm"),
    devices: tuple[str, ...] = ("cpu",),
    embedding_dim: int = 16,
    epochs: int = 2,
    batch_size: int = 256,
    seed: int = 42,
    threads: int = 4,
    iterations: int = 50,
    warmup: int = 10,
) -> dict:
    if len(dataset.labels) < 20 or min(epochs, batch_size, threads, iterations) < 1 or warmup < 0:
        raise ValueError("Need >= 20 rows, positive counts, and non-negative warmup")
    if not models or not devices:
        raise ValueError("At least one model and device are required")
    resolved_devices = [resolve_device(name) for name in devices]
    if dataset.categorical.min() < 0 or dataset.categorical.max() >= buckets:
        raise ValueError("Dataset category IDs are outside the configured hashing range")
    torch.set_num_threads(threads)
    split = int(len(dataset.labels) * 0.8)
    preprocessing = Preprocessor.fit(dataset.dense[:split], buckets)
    dense = preprocessing.normalize(dataset.dense)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(dense[:split])
    cats = torch.from_numpy(dataset.categorical[:split])
    labels = torch.from_numpy(dataset.labels[:split]).reshape(-1, 1)
    report = {
        "environment": {**environment(), "torch": torch.__version__, "torch_threads": threads},
        "data_source": dataset.source,
        "target": dataset.target,
        "split": {
            "method": "first 80% train, final 20% holdout; no timestamps inferred",
            "train_rows": split,
            "holdout_rows": len(dataset.labels) - split,
        },
        "seed": seed,
        "runs": [],
    }
    for name, device in zip(devices, resolved_devices, strict=True):
        for kind in models:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = make_model(kind, buckets, embedding_dim).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            loss_function = nn.BCEWithLogitsLoss()
            random = torch.Generator().manual_seed(seed)
            losses = []
            synchronize(device)
            started = time.perf_counter()
            for _ in range(epochs):
                model.train()
                permutation = torch.randperm(split, generator=random)
                running_loss = 0.0
                for offset in range(0, split, batch_size):
                    indices = permutation[offset : offset + batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x[indices].to(device), cats[indices].to(device))
                    loss = loss_function(logits, labels[indices].to(device))
                    loss.backward()
                    optimizer.step()
                    running_loss += loss.detach().item() * len(indices)
                losses.append(running_loss / split)
            synchronize(device)
            training_seconds = time.perf_counter() - started
            model.eval()
            predictions = []
            with torch.inference_mode():
                for offset in range(split, len(dense), batch_size):
                    logits = model(
                        torch.from_numpy(dense[offset : offset + batch_size]).to(device),
                        torch.from_numpy(dataset.categorical[offset : offset + batch_size]).to(
                            device
                        ),
                    )
                    predictions.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
            checkpoint = output / f"{dataset.target}_{kind}_{name.replace(':', '-')}.pt"
            torch.save(
                {
                    "checkpoint_version": 1,
                    "model": kind,
                    "target": dataset.target,
                    "data_source": dataset.source,
                    "embedding_dim": embedding_dim,
                    "preprocessor": preprocessing.to_dict(),
                    "seed": seed,
                    "state_dict": {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    },
                },
                checkpoint,
            )
            # Optimizer state is not part of inference memory.
            model.zero_grad(set_to_none=True)
            del optimizer, loss, logits
            if device.type == "cuda":
                torch.cuda.empty_cache()
            run = {
                "model": kind,
                "device": name,
                "device_name": (
                    torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
                ),
                "cuda_runtime": torch.version.cuda if device.type == "cuda" else None,
                "checkpoint": str(checkpoint),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "parameter_bytes": sum(
                    parameter.numel() * parameter.element_size() for parameter in model.parameters()
                ),
                "training_seconds": training_seconds,
                "training_examples_per_second": split * epochs / training_seconds,
                "training_boundary": "epochs, transfers, loss, optimizer; excludes parsing",
                "epoch_log_losses": losses,
                "holdout": binary_metrics(dataset.labels[split:], np.concatenate(predictions)),
                "inference": benchmark_model(
                    model,
                    dense[split:],
                    dataset.categorical[split:],
                    device,
                    [1, 8, 32, 64],
                    iterations,
                    warmup,
                ),
                "process_rss_bytes_after_run": environment()["process_rss_bytes"],
            }
            report["runs"].append(run)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_json(output / "comparison.json", report)
    return report
