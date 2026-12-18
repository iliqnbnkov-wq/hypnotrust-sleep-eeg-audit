"""Candidate 4 network and data access, exactly as declared in PROTOCOL_AMENDMENT_1.md."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

CONTEXT = 2  # epochs on each side
SEED = 42
PASSES = 15
BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-3


class EpochEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=50, stride=6), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(8), nn.Dropout(0.5),
            nn.Conv1d(64, 128, kernel_size=8, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, padding="same"), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(4), nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):  # (N, 2, 3000) -> (N, 128)
        return self.net(x).squeeze(-1)


class ContextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = EpochEncoder()
        self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(256, 5))

    def forward(self, x):  # (B, 5, 2, 3000) -> (B, 5) logits
        b, k = x.shape[:2]
        z = self.encoder(x.reshape(b * k, *x.shape[2:])).reshape(b, k, -1)
        out, _ = self.gru(z)
        return self.head(out[:, k // 2])


def context_index(subject: np.ndarray, recording: np.ndarray) -> np.ndarray:
    """For every window row, the row indices of its 2*CONTEXT+1 neighbours (edges repeated)."""
    n = len(subject)
    idx = np.empty((n, 2 * CONTEXT + 1), dtype=np.int64)
    key = np.char.add(subject.astype(str), recording.astype(str))
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], n]
    for s, e in zip(starts, ends):
        rows = np.arange(s, e)
        for j, off in enumerate(range(-CONTEXT, CONTEXT + 1)):
            idx[s:e, j] = np.clip(rows + off, s, e - 1)
    return idx


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=5).astype(float)
    return torch.tensor(len(y) / (5 * np.maximum(counts, 1)), dtype=torch.float32)


def train(x: torch.Tensor, ctx: np.ndarray, rows: np.ndarray, y: np.ndarray, device: str, log=print) -> ContextNet:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = ContextNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y[rows]).to(device))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    rng = np.random.default_rng(SEED)
    for p in range(PASSES):
        model.train()
        order = rng.permutation(rows)
        total = 0.0
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            xb = x[torch.from_numpy(ctx[b].reshape(-1))].reshape(len(b), 2 * CONTEXT + 1, 2, -1)
            xb = xb.to(device, non_blocking=True).float()
            yb = torch.from_numpy(y[b].astype(np.int64)).to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(b)
        log(f"  pass {p + 1}/{PASSES} loss {total / len(order):.4f}")
    return model


@torch.no_grad()
def predict(model: ContextNet, x: torch.Tensor, ctx: np.ndarray, rows: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), 1024):
        b = rows[i:i + 1024]
        xb = x[torch.from_numpy(ctx[b].reshape(-1))].reshape(len(b), 2 * CONTEXT + 1, 2, -1).to(device).float()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(torch.softmax(model(xb).float(), 1).cpu().numpy())
    return np.concatenate(out)
