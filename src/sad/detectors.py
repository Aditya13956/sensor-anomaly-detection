"""Three unsupervised detectors sharing one interface: fit(x_train) / score(x).

Higher score = more anomalous. Each detector sees only the raw univariate
series; windowing happens inside the detector.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn


def sliding_windows(x: np.ndarray, size: int) -> np.ndarray:
    """(n,) -> (n - size + 1, size) view of overlapping windows."""
    return np.lib.stride_tricks.sliding_window_view(x, size)


def _align(window_scores: np.ndarray, n: int, size: int) -> np.ndarray:
    """Give each timestep the score of the window that *ends* at it (causal)."""
    out = np.full(n, window_scores[0], dtype=np.float64)
    out[size - 1 :] = window_scores
    return out


class RollingZScore:
    """Baseline: |x_t - rolling mean| / rolling std over the previous `size` points."""

    name = "rolling_zscore"

    def __init__(self, size: int = 48):
        self.size = size

    def fit(self, x: np.ndarray) -> "RollingZScore":
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        w = sliding_windows(x, self.size)
        mu, sd = w[:, :-1].mean(1), w[:, :-1].std(1) + 1e-6
        return _align(np.abs(w[:, -1] - mu) / sd, len(x), self.size)


class _Scaler:
    def fit(self, x: np.ndarray) -> "_Scaler":
        self.mu, self.sd = float(x.mean()), float(x.std() + 1e-6)
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd


def _window_features(w: np.ndarray) -> np.ndarray:
    """Per-window summary features for Isolation Forest."""
    diff = np.diff(w, axis=1)
    return np.column_stack(
        [w[:, -1], w.mean(1), w.std(1), w.min(1), w.max(1), w[:, -1] - w.mean(1),
         np.abs(diff).mean(1), diff[:, -1]]
    )


class IsolationForestDetector:
    name = "isolation_forest"

    def __init__(self, size: int = 48, seed: int = 0):
        self.size, self.seed = size, seed

    def fit(self, x: np.ndarray) -> "IsolationForestDetector":
        self.scaler = _Scaler().fit(x)
        feats = _window_features(sliding_windows(self.scaler(x), self.size))
        self.model = IsolationForest(n_estimators=200, random_state=self.seed).fit(feats)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        feats = _window_features(sliding_windows(self.scaler(x), self.size))
        return _align(-self.model.score_samples(feats), len(x), self.size)


class _ConvAE(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 8, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(8, 16, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose1d(16, 1, 2, stride=2),
        )
        self.size = size

    def forward(self, x):  # x: (b, 1, size)
        return self.dec(self.enc(x))[..., : self.size]


class ConvAutoencoder:
    """1-D convolutional autoencoder (PyTorch). Score = window reconstruction MSE."""

    name = "conv_autoencoder"

    def __init__(self, size: int = 48, epochs: int = 30, lr: float = 1e-3, seed: int = 0):
        assert size % 4 == 0, "window size must be divisible by 4"
        self.size, self.epochs, self.lr, self.seed = size, epochs, lr, seed

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        w = sliding_windows(self.scaler(x), self.size).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(w)).unsqueeze(1)

    def fit(self, x: np.ndarray) -> "ConvAutoencoder":
        torch.manual_seed(self.seed)
        self.scaler = _Scaler().fit(x)
        data = self._tensor(x)
        self.model = _ConvAE(self.size)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(data))
            for i in range(0, len(data), 128):
                batch = data[perm[i : i + 128]]
                loss = nn.functional.mse_loss(self.model(batch), batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def score(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        data = self._tensor(x)
        err = ((self.model(data) - data) ** 2).mean(dim=(1, 2)).numpy()
        return _align(err, len(x), self.size)


DETECTORS = {d.name: d for d in (RollingZScore, IsolationForestDetector, ConvAutoencoder)}
