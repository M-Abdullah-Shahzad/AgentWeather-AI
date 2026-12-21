"""A learned model blended with the value observed now.

A model that forecasts all 24 hours at once is good at tomorrow and poor at the next hour,
where "no change" is hard to beat. The blend trusts the current value most for the first
hour and less for each later one:

    forecast(h) = (1 - w(h)) * model(h) + w(h) * now,   w(h) = weight * exp(-(h - 1) / decay)

`weight` and `decay` are chosen on the validation folds. Weight 0 is the plain model.
"""

import numpy as np

from agentweather.training.dataset import HORIZONS
from agentweather.training.models.base import Forecaster, clip
from agentweather.training.models.baselines import Persistence
from agentweather.training.targets import Target

# No blend, then every combination of first-hour weight and decay in hours
SETTINGS: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    *((w / 10, d) for w in range(1, 11) for d in (1.0, 2.0, 4.0, 8.0, 16.0)),
)


def blend(
    model: np.ndarray, now: np.ndarray, weight: float, decay_h: float, target: Target
) -> np.ndarray:
    """Both arrays: (n_origins, 24, outputs). A missing current value leaves the model's."""
    share = (weight * np.exp(-(HORIZONS - 1) / decay_h))[None, :, None]
    return clip((1 - share) * model + share * np.where(np.isnan(now), model, now), target)


class HorizonBlend(Forecaster):
    def __init__(self, base: Forecaster, weight: float, decay_h: float) -> None:
        super().__init__()
        self.base, self.weight, self.decay_h = base, weight, decay_h
        self.name, self.family = base.name, base.family

    def fit(self, frame, target, period):
        self.target = target
        self.base.fit(frame, target, period)
        self.now = Persistence().fit(frame, target, period)
        return self

    def _predict(self, frame, origins):
        return blend(
            self.base.predict(frame, origins),
            self.now.predict(frame, origins),
            self.weight,
            self.decay_h,
            self.target,
        )

    def params(self):
        return {**self.base.params(), "now_weight": self.weight, "now_decay_h": self.decay_h}
