"""The interface every forecasting model implements.

fit(frame, target, period): learn from origins and labels inside `period` only.
predict(frame, origins): forecasts for h = 1..24 from each origin, shape
    (n_origins, 24, target.outputs), using only rows at or before each origin.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from agentweather.training.dataset import Period
from agentweather.training.targets import Target


class NotApplicable(ValueError):
    """The model family does not suit this target (e.g. SARIMAX for a probability)."""


class Forecaster(ABC):
    name: str = "forecaster"
    family: str = "baseline"

    def __init__(self) -> None:
        self.target: Target | None = None

    @abstractmethod
    def fit(self, frame: pd.DataFrame, target: Target, period: Period) -> "Forecaster": ...

    @abstractmethod
    def _predict(self, frame: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray: ...

    def predict(self, frame: pd.DataFrame, origins: pd.DatetimeIndex) -> np.ndarray:
        if self.target is None:
            raise RuntimeError(f"{self.name} is not fitted")
        if len(origins) == 0:
            return np.empty((0, 24, self.target.outputs))
        return clip(self._predict(frame, origins), self.target)

    def params(self) -> dict[str, Any]:
        return {}


def clip(pred: np.ndarray, target: Target) -> np.ndarray:
    """Keep forecasts physically possible (no negative rain, humidity <= 100 %)."""
    lo = -np.inf if target.lower is None else target.lower
    hi = np.inf if target.upper is None else target.upper
    return np.clip(pred, lo, hi)
