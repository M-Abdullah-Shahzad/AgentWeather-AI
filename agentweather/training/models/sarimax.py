"""SARIMAX with daily seasonality as Fourier terms.

* Seasonality: hourly data with a 24-step seasonal ARIMA is very slow to fit, so the
  daily cycle enters as K sin/cos pairs of the hour of day. They are exogenous but
  deterministic, so their future values are known at the origin (no leakage).
* Stationarity: an ADF test on the training series picks d = 0 (stationary around the
  daily cycle) or d = 1; the (p, q) order is chosen by AIC from a small grid.
* Missing values: imputed observations are left as NaN; the Kalman filter skips them
  instead of learning from imputed values.
* Parameters are estimated once on the last `fit_days` of the training period. Each
  forecast re-runs the filter with those parameters on the `context_days` before the
  origin, then forecasts 24 steps.

Not used for precipitation (zero-inflated, far from Gaussian), rain probability or
wind direction (circular); `NotApplicable` is raised for those.
"""

import logging
import warnings

import numpy as np
import pandas as pd

from agentweather.training.dataset import HOUR, MAX_HORIZON, Period, label_matrix
from agentweather.training.models.base import Forecaster, NotApplicable
from agentweather.training.targets import Target

log = logging.getLogger(__name__)

ORDERS = ((1, 1), (2, 1), (1, 2))  # (p, q) candidates


def available() -> tuple[bool, str]:
    """statsmodels needs SciPy's compiled extensions; report why it cannot load."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: F401
        from statsmodels.tsa.stattools import adfuller  # noqa: F401
    except ImportError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def fourier(index: pd.DatetimeIndex, k: int) -> np.ndarray:
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60
    cols = []
    for i in range(1, k + 1):
        cols += [np.sin(2 * np.pi * i * hour / 24), np.cos(2 * np.pi * i * hour / 24)]
    return np.column_stack(cols)


def adf_differencing(series: pd.Series) -> int:
    """0 if the ADF test rejects a unit root at 5 %, else 1."""
    from statsmodels.tsa.stattools import adfuller

    clean = series.dropna().to_numpy()
    if len(clean) < 50:
        return 1
    try:  # statsmodels >= 0.15 warns unless the result type is chosen explicitly
        result = adfuller(clean, maxlag=48, autolag="AIC", result_object=False)
    except TypeError:  # older statsmodels
        result = adfuller(clean, maxlag=48, autolag="AIC")
    return 0 if result[1] < 0.05 else 1


class SarimaxForecaster(Forecaster):
    name = "sarimax"
    family = "statistical"

    def __init__(self, fit_days: int = 60, context_days: int = 14, fourier_k: int = 2) -> None:
        super().__init__()
        self.fit_days, self.context_days, self.fourier_k = fit_days, context_days, fourier_k

    @staticmethod
    def applicable(target: Target) -> bool:
        return target.kind == "regression" and target.name != "precip_mm"

    def _series(self, frame: pd.DataFrame, target: Target) -> pd.Series:
        return pd.Series(label_matrix(frame, target, 0)[:, 0], index=frame.index)

    def _model(self, endog: pd.Series):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        p, q = self.order
        return SARIMAX(
            endog.to_numpy(),
            exog=fourier(endog.index, self.fourier_k),
            order=(p, self.d, q),
            trend="c" if self.d == 0 else "n",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

    def fit(self, frame, target, period: Period):
        if not self.applicable(target):
            raise NotApplicable(f"SARIMAX is not used for {target.name}")
        self.target = target
        start = max(period.start, period.end - pd.Timedelta(self.fit_days, unit="D") + HOUR)
        series = self._series(frame, target).loc[start : period.end]
        if series.notna().sum() < 24 * 7:
            raise ValueError(f"sarimax: under a week of observed {target.name}")
        self.d = adf_differencing(series)
        best = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for order in ORDERS:
                self.order = order
                res = self._model(series).fit(disp=False, maxiter=200)
                if best is None or res.aic < best[0]:
                    best = (res.aic, order, res.params)
        if caught:
            log.info("sarimax %s: %d estimation warnings", target.name, len(caught))
        self.aic, self.order, self.coef = best
        return self

    def _predict(self, frame, origins):
        series = self._series(frame, self.target)
        context = pd.Timedelta(self.context_days, unit="D")
        out = np.full((len(origins), MAX_HORIZON, 1), np.nan)
        for i, origin in enumerate(origins):
            window = series.loc[origin - context + HOUR : origin]
            if window.notna().sum() < 24:
                continue  # too little recent data to forecast from
            future = pd.date_range(origin + HOUR, periods=MAX_HORIZON, freq="h")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # filter-only runs repeat fit-time warnings
                res = self._model(window).filter(self.coef)
                out[i, :, 0] = res.forecast(MAX_HORIZON, exog=fourier(future, self.fourier_k))
        return out

    def params(self):
        p, q = self.order
        return {
            "order": [p, self.d, q],
            "fourier_k": self.fourier_k,
            "fit_days": self.fit_days,
            "aic": round(float(self.aic), 1),
        }
