"""Forecast targets: what each one is, where its label comes from, how it is scored.

Labels at horizon h are the observed values at t + h taken from `weather_features`
(the same fused, quality-checked observations the `weather_targets` group stores
for h = 24). A label is missing when any observation it depends on was imputed at
t + h: the same rule as `core.TARGET_INPUT_BITS`, applied to every horizon.
"""

from dataclasses import dataclass
from typing import Literal

from agentweather.pipelines.core import TARGET_INPUT_BITS

Kind = Literal["regression", "probability", "circular"]


@dataclass(frozen=True)
class Target:
    name: str  # public name (API, dashboard, registry)
    columns: tuple[str, ...]  # observed column(s) in weather_features that form the label
    input_bits: int  # imputed_flags bits that invalidate the label
    kind: Kind
    unit: str
    lower: float | None = None  # physical bounds predictions are clipped to
    upper: float | None = None
    # MAPE is reported only where values stay well away from zero
    mape: bool = False
    # A dry season leaves persistence almost no error to compare with (see relative())
    mostly_zero: bool = False

    @property
    def outputs(self) -> int:
        return len(self.columns)


TARGETS: tuple[Target, ...] = (
    Target("aqi", ("aqi",), TARGET_INPUT_BITS["target_aqi"], "regression", "US AQI", 0, 500, True),
    Target(
        "temperature_c",
        ("temperature_c",),
        TARGET_INPUT_BITS["target_temperature_c"],
        "regression",
        "°C",
        -60,
        60,
    ),
    Target(
        "precip_mm",
        ("precip_mm",),
        TARGET_INPUT_BITS["target_precip_mm"],
        "regression",
        "mm/h",
        0,
        mostly_zero=True,
    ),
    Target(
        "rain_probability",
        ("is_raining",),
        TARGET_INPUT_BITS["target_rain_probability"],
        "probability",
        "probability",
        0,
        1,
    ),
    Target(
        "humidity_pct",
        ("humidity_pct",),
        TARGET_INPUT_BITS["target_humidity_pct"],
        "regression",
        "%",
        0,
        100,
        True,
    ),
    Target(
        "uv_index", ("uv_index",), TARGET_INPUT_BITS["target_uv_index"], "regression", "index", 0
    ),
    Target(
        "wind_speed_ms",
        ("wind_speed_ms",),
        TARGET_INPUT_BITS["target_wind_speed_ms"],
        "regression",
        "m/s",
        0,
    ),
    # Direction is learned as (sin, cos) and scored as an angle
    Target(
        "wind_dir_deg",
        ("wind_dir_sin", "wind_dir_cos"),
        TARGET_INPUT_BITS["target_wind_dir_sin"],
        "circular",
        "°",
        -1,
        1,
    ),
)

BY_NAME = {t.name: t for t in TARGETS}
