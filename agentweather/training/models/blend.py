"""A learned model blended with the value observed now.

A model that forecasts all 24 hours at once is good at tomorrow and poor at the next hour,
where "no change" is hard to beat. The blend gives each hour ahead its own share of the
current value:

    forecast(h) = (1 - share(h)) * model(h) + share(h) * now

The 24 shares are chosen on the validation folds, one hour at a time (pipeline.learn_blend).
A single decaying share cannot serve air quality, which needs nearly all of the current
value for the next hour and about half of it for the rest of the day. Share 0 everywhere
is the plain model.
"""

import numpy as np

from agentweather.training.dataset import HORIZONS
from agentweather.training.models.base import Forecaster, clip
from agentweather.training.models.baselines import Persistence
from agentweather.training.targets import Target

# Candidate share of the current value for one hour ahead
SHARES: np.ndarray = np.round(np.arange(0.0, 1.0001, 0.05), 2)
PLAIN: np.ndarray = np.zeros(len(HORIZONS))


def decaying(weight: float, decay_h: float) -> np.ndarray:
    """Shares of a blend saved before per-hour shares (artifacts.METHOD 2):
    weight * exp(-(h - 1) / decay_h)."""
    return weight * np.exp(-(HORIZONS - 1) / decay_h)


def blend(model: np.ndarray, now: np.ndarray, shares, target: Target) -> np.ndarray:
    """Both arrays: (n_origins, 24, outputs); `shares`: one per hour ahead. A missing
    current value leaves the model's."""
    share = np.asarray(shares, dtype="float64")[None, :, None]
    return clip((1 - share) * model + share * np.where(np.isnan(now), model, now), target)


class HorizonBlend(Forecaster):
    def __init__(self, base: Forecaster, shares) -> None:
        super().__init__()
        self.base = base
        self.shares = np.asarray(shares, dtype="float64")
        self.name, self.family = base.name, base.family

    def now_shares(self) -> np.ndarray:
        """The share of the current value for each hour ahead."""
        shares = self.__dict__.get("shares")
        if shares is None:  # unpickled from an older version
            return decaying(self.weight, self.decay_h)
        return shares

    def fit(self, frame, target, period):
        self.target = target
        self.base.fit(frame, target, period)
        self.now = Persistence().fit(frame, target, period)
        return self

    def _predict(self, frame, origins):
        return blend(
            self.base.predict(frame, origins),
            self.now.predict(frame, origins),
            self.now_shares(),
            self.target,
        )

    def params(self):
        return {**self.base.params(), "now_shares": [round(float(s), 2) for s in self.now_shares()]}
