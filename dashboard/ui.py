"""Shared labels, formatting, charts and page parts."""

import logging

import pandas as pd
import streamlit as st

from agentweather.agents.rules import (
    ALERT_RULES,
    AUDIENCE_NAMES,
    METRIC_NAMES,
    METRIC_UNITS,
    RULE_NAMES,
    format_value,
)
from agentweather.config import get_settings

__all__ = ["AUDIENCE_NAMES", "METRIC_NAMES", "METRIC_UNITS", "RULE_NAMES", "format_value"]

log = logging.getLogger(__name__)

ICONS = {
    "aqi": ":material/aq:",
    "temperature_c": ":material/thermostat:",
    "rain_probability": ":material/rainy:",
    "humidity_pct": ":material/humidity_percentage:",
    "uv_index": ":material/wb_sunny:",
    "wind_speed_ms": ":material/air:",
}
MODEL_NAMES = {
    "persistence": "Persistence (baseline)",
    "seasonal_persistence": "Same hour yesterday (baseline)",
    "climatology": "Climatology (baseline)",
    "ridge": "Ridge regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "sarimax": "SARIMAX",
    "lstm": "LSTM",
}
AGENT_NAMES = {"alert": "Alert agent", "weather_report": "Report agent", "assistant": "Assistant"}
ERROR_NAMES = {"rmse": "RMSE", "brier": "Brier score", "angular_mae": "Mean angle error"}
# (highest value in the band, name, badge colour): US EPA AQI and WHO UV categories
AQI_BANDS = (
    (50, "Good", "green"),
    (100, "Moderate", "yellow"),
    (150, "Unhealthy for sensitive groups", "orange"),
    (200, "Unhealthy", "red"),
    (300, "Very unhealthy", "violet"),
    (float("inf"), "Hazardous", "red"),
)
UV_BANDS = (
    (2, "Low", "green"),
    (5, "Moderate", "yellow"),
    (7, "High", "orange"),
    (10, "Very high", "red"),
    (float("inf"), "Extreme", "violet"),
)
COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
CHART_HEIGHT = 320
_FEATURES = {
    **METRIC_NAMES,
    "pressure_hpa": "Pressure",
    "pm2_5": "PM2.5",
    "is_raining": "Rain",
    "wind_dir_sin": "Wind direction (east-west)",
    "wind_dir_cos": "Wind direction (north-south)",
    "horizon_h": "Hours ahead",
    "target_hour_sin": "Hour being forecast (sine)",
    "target_hour_cos": "Hour being forecast (cosine)",
    "hour_sin": "Hour of day (sine)",
    "hour_cos": "Hour of day (cosine)",
    "doy_sin": "Time of year (sine)",
    "doy_cos": "Time of year (cosine)",
}


def timezone() -> str:
    return get_settings().timezone


def local(values):
    """UTC stamps in the configured city time zone."""
    if isinstance(values, pd.Series):
        return pd.to_datetime(values, utc=True).dt.tz_convert(timezone())
    return pd.Timestamp(values).tz_convert(timezone())


def ago(stamp) -> str:
    hours = int((pd.Timestamp.now(tz="UTC") - pd.Timestamp(stamp)).total_seconds() // 3600)
    if hours < 1:
        return "less than an hour ago"
    if hours < 48:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    return f"{hours // 24} days ago"


def band(bands: tuple, value: float) -> tuple[str, str]:
    """(name, colour) of the band holding `value`, rounded as it is displayed."""
    return next((name, color) for top, name, color in bands if round(value) <= top)


def compass(degrees: float) -> str:
    return COMPASS[round(degrees / 45) % 8]


def feature_label(name: str) -> str:
    """'aqi_roll_mean_24h' -> 'Air quality index, 24 h mean'."""
    if name in _FEATURES:
        return _FEATURES[name]
    for base in sorted(_FEATURES, key=len, reverse=True):
        if not name.startswith(f"{base}_"):
            continue
        kind, _, hours = name.removeprefix(f"{base}_").rpartition("_")
        if f"{kind}_{hours}" == "same_hour_yesterday":
            return f"{_FEATURES[base]}, same hour yesterday"
        words = {
            "lag": "{} earlier",
            "diff": "change over {}",
            "roll_mean": "{} mean",
            "roll_std": "{} variability",
        }.get(kind)
        if words:
            return f"{_FEATURES[base]}, {words.format(hours.replace('h', ' h'))}"
    return name.replace("_", " ").capitalize()


def load(loader, label: str):
    """Loader result, or None after showing an error."""
    try:
        return loader()
    except Exception as exc:
        log.error("%s could not be loaded (%s)", label, type(exc).__name__)
        st.error(
            f"{label} could not be loaded. Check the Feature Store or API connection.",
            icon=":material/cloud_off:",
        )
        return None


def header(title: str, caption: str) -> None:
    st.title(title, anchor=False)
    st.caption(caption)


def empty(message: str, command: str) -> None:
    with st.container(border=True):
        st.markdown(f":material/hourglass_empty: {message}")
        st.code(command, language="bash")


def card(title: str, caption: str | None = None):
    box = st.container(border=True)
    box.subheader(title, anchor=False)
    if caption:
        box.caption(caption)
    return box


def level_badge(level: str) -> str:
    color = "red" if level == "high" else "orange"
    return f":{color}-badge[:material/warning: {level.capitalize()}]"


def confidence_badge(level: str) -> str:
    """Badge for the confidence of a forecast (agentweather/training/confidence.py)."""
    color, icon = {
        "high": ("green", "verified"),
        "medium": ("blue", "check"),
        "low": ("orange", "help"),
    }.get(level, ("gray", "help"))
    return f":{color}-badge[:material/{icon}: {level.capitalize()} confidence]"


def format_error(metric: str, error: float) -> str:
    """Typical error with its unit, with a decimal where a whole number would read 0."""
    if metric == "aqi":
        return f"{error:.0f} points"
    if metric == "uv_index":
        return f"{error:.1f}"
    if metric == "humidity_pct":
        return f"{error:.0f} points"
    if metric == "precip_mm":
        return f"{error:.2f} mm/h"
    return format_value(metric, error)


def sidebar() -> None:
    with st.sidebar:
        st.caption(
            f"{get_settings().city_name or 'City not set'} · times in {timezone()}. "
            "The pipeline runs every hour."
        )
        if st.button("Refresh data", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.rerun()


def alert_limits(metric: str, scale: float = 1) -> list[dict]:
    """Reference lines at the hazard limits of `metric`. A chance of rain has no limit of its
    own, so its line is the chance that raises the alert."""

    def limit(rule) -> float:
        is_chance = rule.metric == "rain_probability" and rule.trigger is not None
        return rule.trigger if is_chance else rule.threshold

    return [
        {
            "yAxis": limit(rule) * scale,
            "label": {
                "formatter": f"{RULE_NAMES[rule.rule_id]}: {format_value(metric, limit(rule))}",
                "position": "insideEndTop",
            },
        }
        for rule in ALERT_RULES
        if rule.metric == metric
    ]


def line_chart(
    frame: pd.DataFrame,
    x: str,
    y: str,
    alt: str,
    *,
    name: str,
    limits: list[dict] | None = None,
    number_format: str = "%.1f",
    unit: str = "",
) -> None:
    """One series over ordered labels. Limits are drawn only near the data, so a
    far-away threshold does not flatten the line."""
    low, high = float(frame[y].min()), float(frame[y].max())
    spread = max(high - low, 1e-9)
    near = [m for m in limits or [] if low - spread <= m["yAxis"] <= high + spread]
    top = max([high, *(m["yAxis"] for m in near)])
    bottom = min([low, *(m["yAxis"] for m in near)])
    pad = (top - bottom) * 0.1 or 1
    series = {
        "type": "line",
        "name": name,
        "encode": {"x": x, "y": y},
        "showSymbol": False,
        "symbolSize": 8,
        "lineStyle": {"width": 2},
        "areaStyle": {"opacity": 0.1, "origin": "start"},
    }
    if near:
        series["markLine"] = {"symbol": "none", "data": near}
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": number_format},
            "grid": {"left": 8, "right": 36, "top": 36, "bottom": 8, "containLabel": True},
            "dataset": {"source": frame[[x, y]].reset_index(drop=True)},
            "xAxis": {"type": "category", "boundaryGap": False, "axisTick": {"show": False}},
            "yAxis": {
                "type": "value",
                "name": unit,
                "scale": True,
                "min": 0 if low >= 0 and bottom - pad < 0 else round(bottom - pad, 2),
                "max": round(top + pad, 2),
                "axisLabel": {"showMaxLabel": False, "showMinLabel": False},
            },
            "series": [series],
        },
        height=CHART_HEIGHT,
        alt=alt,
    )


def bar_chart(
    frame: pd.DataFrame,
    category: str,
    value: str,
    alt: str,
    *,
    name: str,
    horizontal: bool = False,
    number_format: str = "%.2f",
    reference: tuple[float, str] | None = None,
) -> None:
    """Bars in row order (horizontal charts list the first row at the top)."""
    amount = {"type": "value"}
    groups = {"type": "category", "axisTick": {"show": False}}
    if horizontal:
        groups |= {"inverse": True, "axisLabel": {"width": 240, "overflow": "truncate"}}
    series = {
        "type": "bar",
        "name": name,
        "barMaxWidth": 22,
        "encode": {"x": value, "y": category} if horizontal else {"x": category, "y": value},
    }
    if horizontal and frame[value].min() >= 0:
        series["label"] = {"show": True, "position": "right", "formatter": number_format}
    if reference:
        axis = "xAxis" if horizontal else "yAxis"
        mark = {axis: reference[0], "label": {"formatter": reference[1]}}
        if horizontal:
            mark["label"]["position"] = "start"  # the top: the category axis is inverted
        series["markLine"] = {"symbol": "none", "data": [mark]}
    st.echarts_chart(
        {
            "tooltip": {
                "trigger": "axis",
                "axisPointer": {"type": "shadow"},
                "valueFormatter": number_format,
            },
            "grid": {
                "left": 8,
                "right": 56 if horizontal else 16,
                "top": 28,
                "bottom": 8,
                "containLabel": True,
            },
            "dataset": {"source": frame[[category, value]].reset_index(drop=True)},
            "xAxis": amount if horizontal else groups,
            "yAxis": groups if horizontal else amount,
            "series": [series],
        },
        height=80 + 30 * len(frame) if horizontal else CHART_HEIGHT,
        alt=alt,
    )
