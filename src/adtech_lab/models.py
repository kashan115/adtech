from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from adtech_lab.data import CATEGORICAL_FIELDS, DENSE_FIELDS, Preprocessor, Record


class LogisticCTR(nn.Module):
    def __init__(self, buckets: int) -> None:
        super().__init__()
        self.dense = nn.Linear(DENSE_FIELDS, 1)
        self.categories = nn.ModuleList(nn.Embedding(buckets, 1) for _ in range(CATEGORICAL_FIELDS))
        for table in self.categories:
            nn.init.zeros_(table.weight)

    def forward(self, dense: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        logits = self.dense(dense)
        for index, table in enumerate(self.categories):
            logits = logits + table(categorical[:, index])
        return logits


class EmbeddingModel(nn.Module):
    def __init__(self, buckets: int, embedding_dim: int) -> None:
        super().__init__()
        self.categories = nn.ModuleList(
            nn.Embedding(buckets, embedding_dim) for _ in range(CATEGORICAL_FIELDS)
        )

    def embeddings(self, categorical: torch.Tensor) -> list[torch.Tensor]:
        return [table(categorical[:, index]) for index, table in enumerate(self.categories)]


class MLPCTR(EmbeddingModel):
    def __init__(self, buckets: int, embedding_dim: int) -> None:
        super().__init__(buckets, embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(DENSE_FIELDS + CATEGORICAL_FIELDS * embedding_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, dense: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([dense, *self.embeddings(categorical)], dim=1))


class DLRMCTR(EmbeddingModel):
    def __init__(self, buckets: int, embedding_dim: int) -> None:
        super().__init__(buckets, embedding_dim)
        self.bottom = nn.Sequential(
            nn.Linear(DENSE_FIELDS, 64), nn.ReLU(), nn.Linear(64, embedding_dim), nn.ReLU()
        )
        features = CATEGORICAL_FIELDS + 1
        indices = torch.tril_indices(features, features, offset=-1)
        self.register_buffer("interaction_indices", indices[0] * features + indices[1])
        interactions = features * (features - 1) // 2
        self.top = nn.Sequential(
            nn.Linear(embedding_dim + interactions, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, dense: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        dense_embedding = self.bottom(dense)
        features = torch.stack([dense_embedding, *self.embeddings(categorical)], dim=1)
        products = torch.bmm(features, features.transpose(1, 2)).flatten(start_dim=1)
        interactions = products[:, self.interaction_indices]
        return self.top(torch.cat([dense_embedding, interactions], dim=1))


def make_model(kind: str, buckets: int, embedding_dim: int = 16) -> nn.Module:
    if buckets < 2 or embedding_dim < 1:
        raise ValueError("buckets must be >= 2 and embedding_dim must be positive")
    if kind == "logistic":
        return LogisticCTR(buckets)
    if kind == "mlp":
        return MLPCTR(buckets, embedding_dim)
    if kind == "dlrm":
        return DLRMCTR(buckets, embedding_dim)
    raise ValueError(f"Unknown model: {kind}")


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("This lab supports cpu or cuda devices only")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; no CPU fallback was used")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} does not exist")
    return device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class ProbabilityModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, dense: torch.Tensor, categorical: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(dense, categorical))


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "cpu") -> None:
        self.device = resolve_device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("checkpoint_version") != 1 or saved.get("target") not in {"ctr", "cvr"}:
            raise ValueError("Unsupported checkpoint version or target")
        self.preprocessor = Preprocessor(**saved["preprocessor"])
        self.model = make_model(saved["model"], self.preprocessor.buckets, saved["embedding_dim"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device).eval()
        self.target: str = saved["target"]
        self.metadata = {key: value for key, value in saved.items() if key != "state_dict"}
        self.version = Path(checkpoint).name

    def predict(self, records: list[Record]) -> np.ndarray:
        dense, categorical = self.preprocessor.transform(records)
        with torch.inference_mode():
            logits = self.model(
                torch.from_numpy(dense).to(self.device),
                torch.from_numpy(categorical).to(self.device),
            )
            return torch.sigmoid(logits).cpu().numpy().reshape(-1)
