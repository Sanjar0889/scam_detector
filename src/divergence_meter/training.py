from __future__ import annotations

import copy
import os
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "divergence_meter_matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, Dataset

from divergence_meter.utils import write_json


class SparseMatrixDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, matrix: sparse.csr_matrix, labels: np.ndarray) -> None:
        self.matrix = matrix
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.matrix.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.from_numpy(self.matrix[index].toarray().ravel()).float()
        return features, self.labels[index]


def _forward(model: nn.Module, batch: list[torch.Tensor] | tuple[torch.Tensor, ...], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    moved = [value.to(device) for value in batch]
    if len(moved) == 2:
        features, labels = moved
        logits = model(features)
    elif len(moved) == 3:
        tokens, lengths, labels = moved
        logits = model(tokens, lengths)
    else:
        raise ValueError(f"Unsupported batch with {len(moved)} values")
    return logits, labels


@torch.no_grad()
def predict_probabilities(model: nn.Module, loader: DataLoader[Any], device: str) -> np.ndarray:
    model.eval()
    probabilities: list[np.ndarray] = []
    for batch in loader:
        logits, _ = _forward(model, batch, device)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.array([], dtype=np.float32)


def train_binary_model(
    model: nn.Module,
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any],
    device: str,
    learning_rate: float,
    weight_decay: float,
    epochs: int,
    patience: int,
    positive_weight: float,
    output_dir: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    wait = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_count = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, labels = _forward(model, batch, device)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss += loss.item() * len(labels)
            train_count += len(labels)

        model.eval()
        validation_loss, validation_count = 0.0, 0
        with torch.no_grad():
            for batch in validation_loader:
                logits, labels = _forward(model, batch, device)
                loss = criterion(logits, labels)
                validation_loss += loss.item() * len(labels)
                validation_count += len(labels)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss / max(1, train_count),
            "validation_loss": validation_loss / max(1, validation_count),
        }
        history.append(row)
        if row["validation_loss"] < best_loss - 1e-5:
            best_loss = row["validation_loss"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, output_dir / "best_state_dict.pt")
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    payload = {"history": history, "best_validation_loss": best_loss, "epochs_completed": len(history), "training_time_seconds": elapsed}
    write_json(payload, output_dir / "training_history.json")
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="train")
    axis.plot([row["epoch"] for row in history], [row["validation_loss"] for row in history], label="validation")
    axis.set(xlabel="Epoch", ylabel="BCE loss", title="Training history")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "training_curve.png", dpi=160)
    plt.close(figure)
    return model, payload
