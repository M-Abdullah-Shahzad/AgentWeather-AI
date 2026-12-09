"""Reference forecasts every model must beat.

* persistence: the value at the origin, for every horizon
* seasonal persistence: the value 24 h before the forecast hour (known at the origin)
* climatology: the training-period mean for the forecast hour's hour-of-day and month
"""

import numpy as np
import pandas as pd

from agentweather.training.dataset import HORIZONS, Period, forecast_times, label_matrix
from agentweather.training.models.base import Forecaster
from agentweather.training.targets import Target


def _values(frame: pd.DataFrame, target: Target) -> np.ndarray:
    return frame[list(target.columns)].to_numpy(dtype="float64")


class Persistence(Forecaster):
    name = "persistence"

    def fit(self, frame, target, period):
        self.target = target
        return self

    def _predict(self, frame, origins):
        pos = frame.index.get_indexer(origins)
        now = _values(frame, self.target)[pos]  # (n, outputs)
        return np.repeat(now[:, None, :], len(HORIZONS), axis=1)


class SeasonalPersistence(Forecaster):
    name = "seasonal_persistence"

    def fit(self, frame, target, period):
        self.target = target
        return self

    def _predict(self, frame, origins):
        pos = frame.index.get_indexer(origins)
        values = _values(frame, self.target)
        # forecast hour t + h → observed hour t + h - 24, which is <= t for h <= 24
        idx = pos[:, None] + HORIZONS[None, :] - 24
        out = values[np.clip(idx, 0, None)]
        out[idx < 0] = np.nan
        return out


class Climatology(Forecaster):
    name = "climatology"

    def fit(self, frame, target, period: Period):
        self.target = target
        rows = frame[(frame.index >= period.start) & (frame.index <= period.end)]
        observed = label_matrix(rows, target, 0)  # this hour's observed (non-imputed) value
        key = pd.MultiIndex.from_arrays([rows.index.month, rows.index.hour])
        table = pd.DataFrame(observed, index=key).groupby(level=[0, 1]).mean()
        fallback = pd.DataFrame(observed, index=rows.index.hour).groupby(level=0).mean()
        self.table, self.fallback = table, fallback
        return self

    def _predict(self, frame, origins):
        flat = forecast_times(origins)
        key = pd.MultiIndex.from_arrays([flat.month, flat.hour])
        out = self.table.reindex(key).to_numpy()
        missing = np.isnan(out).any(axis=1)
        if missing.any():  # a month absent from training: hour-of-day mean
            out[missing] = self.fallback.reindex(flat.hour[missing]).to_numpy()
        return out.reshape(len(origins), len(HORIZONS), self.target.outputs)

    def params(self):
        return {"grouping": "month x hour-of-day"}
