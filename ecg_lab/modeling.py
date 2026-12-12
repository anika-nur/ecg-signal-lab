"""A feature-based baseline and a compact convolutional ECG classifier."""

from __future__ import annotations

import random
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FeatureBaseline:
    def __init__(self) -> None:
        self.models = [make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")) for _ in range(5)]

    def fit(self, x: np.ndarray, y: np.ndarray) -> "FeatureBaseline":
        for i, model in enumerate(self.models):
            model.fit(x, y[:, i])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.column_stack([model.predict_proba(x)[:, 1] for model in self.models])

    def save(self, path: Path) -> None:
        joblib.dump(self, path)


class ConvBlock(nn.Module):
    def __init__(self, incoming: int, outgoing: int, kernel: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(incoming, outgoing, kernel, stride=2, padding=kernel // 2),
            nn.BatchNorm1d(outgoing),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ECGCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            ConvBlock(12, 32, 11),
            ConvBlock(32, 64, 7),
            ConvBlock(64, 96, 5),
            ConvBlock(96, 128, 5),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ECGArray(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> None:
        self.signals = signals
        self.labels = labels.astype(np.float32)
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = int(self.indices[index])
        return torch.from_numpy(np.array(self.signals[row], copy=True)), torch.from_numpy(self.labels[row])


@torch.no_grad()
def cnn_predict(model: ECGCNN, signals: np.ndarray, labels: np.ndarray, indices: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    loader = DataLoader(ECGArray(signals, labels, indices), batch_size=batch_size, num_workers=0)
    result = []
    for xb, _ in loader:
        result.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(result)


def fit_cnn(
    signals: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    output: Path,
    epochs: int = 8,
    batch_size: int = 128,
) -> tuple[ECGCNN, list[dict]]:
    from sklearn.metrics import average_precision_score

    seed_all()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model = ECGCNN().to(device)
    positives = labels[train_idx].sum(axis=0)
    pos_weight = np.clip((len(train_idx) - positives) / np.maximum(positives, 1), 1, 20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    train_loader = DataLoader(ECGArray(signals, labels, train_idx), batch_size=batch_size, shuffle=True, num_workers=0)
    history: list[dict] = []
    best_score, stale = -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        val_prob = cnn_predict(model, signals, labels, val_idx, device, batch_size)
        score = float(np.mean([average_precision_score(labels[val_idx, i], val_prob[:, i]) for i in range(5)]))
        row = {"epoch": epoch, "train_loss": total_loss / len(train_idx), "val_macro_pr_auc": score}
        history.append(row)
        print(f"Epoch {epoch}: loss={row['train_loss']:.4f}, validation macro PR-AUC={score:.4f}", flush=True)
        if score > best_score + 1e-4:
            best_score, stale = score, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_macro_pr_auc": score}, output)
        else:
            stale += 1
        if stale >= 3:
            break
    checkpoint = torch.load(output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return model, history
