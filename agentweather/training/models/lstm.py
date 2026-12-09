"""LSTM sequence model (PyTorch, CPU). Optional: only used when torch is installed.

Input: the last `lookback` hours of the observed signals plus time-of-day/year
encodings, standardised with training-period statistics. Output: all 24 horizons
at once for one target (sigmoid for rain probability). Labels that are missing
(imputed label hour) are masked out of the loss. Training is seeded and
single-threaded so runs are reproducible.

It competes with the other families on the validation period like any model and is
selected only if it wins there; the evaluation report says whether it added value.
"""

import numpy as np
import pandas as pd

from agentweather.features.engineering import BASE_COLS
from agentweather.training.dataset import (
    MAX_HORIZON,
    Period,
    label_grid,
    reference_grid,
    usable,
)
from agentweather.training.models.base import Forecaster
from agentweather.training.targets import Target

try:  # optional dependency; the module is imported only when torch is installed
    import torch

    class _Net(torch.nn.Module):
        def __init__(self, n_in: int, hidden: int, n_out: int) -> None:
            super().__init__()
            self.lstm = torch.nn.LSTM(n_in, hidden, batch_first=True)
            self.head = torch.nn.Linear(hidden, n_out)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.head(h[-1])

except ImportError:  # pragma: no cover - exercised only without torch
    torch = None

INPUTS = [*BASE_COLS, "wind_dir_sin", "wind_dir_cos", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
SEED = 42


def available() -> bool:
    return torch is not None


class LstmForecaster(Forecaster):
    name = "lstm"
    family = "deep_learning"

    def __init__(
        self, lookback: int = 48, hidden: int = 32, epochs: int = 8, batch: int = 256
    ) -> None:
        super().__init__()
        self.lookback, self.hidden, self.epochs, self.batch = lookback, hidden, epochs, batch

    def _windows(self, frame: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        values = (frame[INPUTS].to_numpy(dtype="float64") - self.mean) / self.std
        values = np.nan_to_num(values)  # features are complete at usable origins
        pos = frame.index.get_indexer(origins)
        idx = pos[:, None] + np.arange(-self.lookback + 1, 1)[None, :]
        out = values[np.clip(idx, 0, None)]
        out[idx < 0] = 0.0
        return out.astype("float32")

    def fit(self, frame, target: Target, period: Period):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)  # deterministic CPU kernels
        self.target = target
        rows = frame[(frame.index >= period.start) & (frame.index <= period.end)]
        self.mean = rows[INPUTS].mean().to_numpy()
        self.std = rows[INPUTS].std().replace(0, 1).fillna(1).to_numpy()
        origins = period.origins(frame)
        # the full lookback window must be usable history
        ok = usable(frame).rolling(self.lookback, min_periods=self.lookback).min().fillna(0) > 0
        origins = origins[ok.reindex(origins).to_numpy()]
        self.residual = target.kind != "probability"
        y = label_grid(frame, origins, target)
        if self.residual:  # learn the change from the same hour yesterday (see tabular.py)
            y = y - reference_grid(frame, origins, list(target.columns))
        y = y.reshape(len(origins), -1)
        if self.residual:
            self.y_mean = np.nanmean(y, axis=0)
            self.y_std = np.where(np.nanstd(y, axis=0) > 0, np.nanstd(y, axis=0), 1.0)
            y = (y - self.y_mean) / self.y_std
        X = torch.from_numpy(self._windows(frame, origins))
        Y = torch.from_numpy(np.nan_to_num(y).astype("float32"))
        M = torch.from_numpy((~np.isnan(y)).astype("float32"))
        self.net = _Net(len(INPUTS), self.hidden, MAX_HORIZON * target.outputs)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(SEED)
        for _ in range(self.epochs):
            for batch in torch.randperm(len(X), generator=gen).split(self.batch):
                out = self.net(X[batch])
                if target.kind == "probability":
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        out, Y[batch], weight=M[batch], reduction="sum"
                    )
                else:
                    loss = (((out - Y[batch]) ** 2) * M[batch]).sum()
                loss = loss / M[batch].sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.n_train_rows = len(X)
        return self

    def _predict(self, frame, origins):
        with torch.no_grad():
            out = self.net(torch.from_numpy(self._windows(frame, origins))).numpy()
        out = out.astype("float64")
        if not self.residual:
            return (1 / (1 + np.exp(-out))).reshape(len(origins), MAX_HORIZON, 1)
        out = (out * self.y_std + self.y_mean).reshape(len(origins), MAX_HORIZON, -1)
        return out + reference_grid(frame, origins, list(self.target.columns))

    def params(self):
        return {
            "lookback_h": self.lookback,
            "hidden": self.hidden,
            "epochs": self.epochs,
            "inputs": len(INPUTS),
        }
