"""Deterministic weather hazard rules and audience templates."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AlertRule:
    """A hazard and the forecast that warns of it.

    `threshold` defines the hazard itself. Forecasts are averages of what may happen, so
    they rarely reach extreme values even when the weather does; `trigger` is the less
    extreme forecast at which the hazard is likely enough to warn. Triggers are chosen on
    past forecasts by scripts/evaluate_alerts.py."""

    rule_id: str
    metric: str
    operator: str
    threshold: float
    level: str
    unit: str
    trigger: float | None = None  # None: warn at the threshold

    def _beyond(self, value: float, limit: float) -> bool:
        if self.operator == ">":
            return value > limit
        if self.operator == ">=":
            return value >= limit
        if self.operator == "<":
            return value < limit
        raise ValueError(f"unsupported alert operator: {self.operator}")

    def matches(self, value: float) -> bool:
        """Whether an observed or forecast value is the hazard."""
        return self._beyond(value, self.threshold)

    def warns(self, value: float) -> bool:
        """Whether a forecast value calls for an alert."""
        return self._beyond(value, self.threshold if self.trigger is None else self.trigger)


ALERT_RULES = (
    AlertRule("aqi_unhealthy", "aqi", ">", 150.0, "high", "US AQI", trigger=130.0),
    AlertRule("extreme_heat", "temperature_c", ">", 40.0, "high", "°C", trigger=39.5),
    AlertRule("extreme_cold", "temperature_c", "<", -10.0, "high", "°C"),
    AlertRule("heavy_precipitation", "precip_mm", ">", 10.0, "high", "mm/h", trigger=3.0),
    AlertRule("rain_likely", "rain_probability", ">=", 0.6, "moderate", "probability", trigger=0.1),
    AlertRule("high_humidity", "humidity_pct", ">", 90.0, "moderate", "%", trigger=86.0),
    AlertRule("low_humidity", "humidity_pct", "<", 20.0, "moderate", "%", trigger=24.0),
    AlertRule("extreme_uv", "uv_index", ">=", 8.0, "high", "index", trigger=7.5),
    AlertRule("strong_wind", "wind_speed_ms", ">", 17.0, "high", "m/s"),
)

RULES = {rule.rule_id: rule for rule in ALERT_RULES}

AUDIENCES = ("public", "sensitive_groups", "outdoor_workers")
METRIC_UNITS = {
    "aqi": "US AQI",
    "temperature_c": "°C",
    "precip_mm": "mm/h",
    "rain_probability": "probability",
    "humidity_pct": "%",
    "uv_index": "index",
    "wind_speed_ms": "m/s",
    "wind_dir_deg": "°",
}
METRIC_NAMES = {
    "aqi": "Air quality index",
    "temperature_c": "Temperature",
    "precip_mm": "Precipitation",
    "rain_probability": "Chance of rain",
    "humidity_pct": "Humidity",
    "uv_index": "UV index",
    "wind_speed_ms": "Wind speed",
    "wind_dir_deg": "Wind direction",
}
RULE_NAMES = {
    "aqi_unhealthy": "Unhealthy air",
    "extreme_heat": "Extreme heat",
    "extreme_cold": "Extreme cold",
    "heavy_precipitation": "Heavy rain",
    "rain_likely": "Rain",
    "high_humidity": "High humidity",
    "low_humidity": "Low humidity",
    "extreme_uv": "Very high UV",
    "strong_wind": "Strong wind",
}
AUDIENCE_NAMES = {
    "public": "the general public",
    "sensitive_groups": "sensitive groups",
    "outdoor_workers": "outdoor workers",
}
AQI_CATEGORIES = (  # US EPA names, by upper limit
    (50, "Good"),
    (100, "Moderate"),
    (150, "Unhealthy for sensitive groups"),
    (200, "Unhealthy"),
    (300, "Very unhealthy"),
)
COMPASS = (
    "north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west",
)
DIGEST_STEP_HOURS = 3
DRY_BELOW = 0.1  # rain probability (0-1) and mm/h


def format_value(metric: str, value: float) -> str:
    if metric == "rain_probability":
        return f"{value * 100:.0f}%"
    if metric in ("aqi", "uv_index"):
        return f"{value:.0f}"
    if metric in ("humidity_pct", "wind_dir_deg"):
        return f"{value:.0f}{METRIC_UNITS[metric]}"
    return f"{value:.1f} {METRIC_UNITS.get(metric, '')}".strip()


def aqi_category(value: float) -> str:
    return next((name for limit, name in AQI_CATEGORIES if round(value) <= limit), "Hazardous")


def describe_value(metric: str, value: float) -> str:
    """Value as alerts and reports state it: the AQI carries its official category and the
    wind direction its compass name, so a language model never has to work them out."""
    text = format_value(metric, value)
    if metric == "aqi":
        return f"{text} ({aqi_category(value)})"
    if metric == "wind_dir_deg":
        return f"from the {COMPASS[round(value / 45) % 8]} ({text})"
    return text


def _local(value, timezone: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp
    return stamp.tz_convert(timezone)


def format_time(value, timezone: str = "UTC") -> str:
    """Time in the city's zone, such as "15:00 PKT on 16 Dec"."""
    stamp = _local(value, timezone)
    return f"{stamp:%H:%M %Z} on {stamp.day} {stamp:%b}"


def template_alert(
    metric: str, value: float, target_time, audience: str, rule_id: str, timezone: str = "UTC"
) -> str:
    if audience not in AUDIENCES:
        raise ValueError(f"unsupported alert audience: {audience}")
    if rule_id == "rain_likely":  # a small hourly chance adds up to likely rain over a day
        return (
            f"{RULE_NAMES[rule_id]} alert for {AUDIENCE_NAMES[audience]}: rain is likely in the "
            f"next 24 hours, with an hourly chance of {format_value(metric, value)} from "
            f"{format_time(target_time, timezone)}."
        )
    return (
        f"{RULE_NAMES[rule_id]} alert for {AUDIENCE_NAMES[audience]}: "
        f"{METRIC_NAMES[metric].lower()} is forecast at {describe_value(metric, value)} "
        f"from {format_time(target_time, timezone)}{possible_limit(rule_id, value)}."
    )


def possible_limit(rule_id: str, value: float) -> str:
    """" and could rise above 40.0 °C" for a forecast that only comes close to the hazard.
    A chance of rain is already a statement of what is possible."""
    rule = RULES[rule_id]
    if rule.metric == "rain_probability" or rule.matches(value):
        return ""
    direction = "fall below" if rule.operator == "<" else "rise above"
    if rule.operator == ">=":
        direction = "reach"
    return f" and could {direction} {format_value(rule.metric, rule.threshold)}"


def forecast_digest(forecasts: list[dict], timezone: str = "UTC") -> str:
    """Low, high and 3-hourly values per metric: everything a summary needs, in about
    2,000 characters instead of 50,000 for the raw rows (LLM free tiers limit tokens)."""
    lines = []
    for metric in METRIC_UNITS:
        rows = sorted(
            (r for r in forecasts if r["metric"] == metric),
            key=lambda r: pd.Timestamp(r["target_ts"]),
        )
        if not rows:
            continue
        series = "; ".join(
            f"{_local(r['target_ts'], timezone):%d %b %H:%M} "
            f"{describe_value(metric, float(r['value']))}"
            for r in rows[::DIGEST_STEP_HOURS]
        )
        if metric == "wind_dir_deg":  # a minimum or maximum angle means nothing
            lines.append(f"{METRIC_NAMES[metric]}: {series}")
            continue
        low = min(rows, key=lambda r: float(r["value"]))
        high = max(rows, key=lambda r: float(r["value"]))
        lines.append(
            f"{METRIC_NAMES[metric]}: low {format_value(metric, float(low['value']))} at "
            f"{format_time(low['target_ts'], timezone)}, "
            f"high {describe_value(metric, float(high['value']))} at "
            f"{format_time(high['target_ts'], timezone)}. Values: {series}"
        )
    return "\n".join(lines)


def template_report(
    forecasts: list[dict], alerts: list[dict], city: str, timezone: str = "UTC"
) -> str:
    """Readable report without an LLM. `alerts`: one entry per active hazard."""
    if not forecasts:
        return f"No verified forecast values are available for {city}."
    span: dict[str, tuple[dict, dict]] = {}
    for metric in METRIC_UNITS:
        rows = [r for r in forecasts if r["metric"] == metric]
        if rows:
            span[metric] = (
                min(rows, key=lambda r: float(r["value"])),
                max(rows, key=lambda r: float(r["value"])),
            )
    sentences = [f"{city} 24-hour weather summary."]
    if "temperature_c" in span:
        low, high = span["temperature_c"]
        sentences.append(
            f"Temperatures range from {format_value('temperature_c', float(low['value']))} "
            f"to {format_value('temperature_c', float(high['value']))}, "
            f"peaking at {format_time(high['target_ts'], timezone)}."
        )
    rain = [m for m in ("rain_probability", "precip_mm") if m in span]
    dry = bool(rain) and all(float(span[m][1]["value"]) < DRY_BELOW for m in rain)
    if dry:
        sentences.append("No significant rain is expected.")
    for metric in ("aqi", "rain_probability", "precip_mm", "humidity_pct", "uv_index",
                   "wind_speed_ms"):
        if metric in span and not (dry and metric in rain):
            high = span[metric][1]
            sentences.append(
                f"{METRIC_NAMES[metric]} peaks at {describe_value(metric, float(high['value']))} "
                f"at {format_time(high['target_ts'], timezone)}."
            )
    hazards = sorted({METRIC_NAMES[a["metric"]].lower() for a in alerts})
    sentences.append(
        f"Alerts are active for {', '.join(hazards)}." if hazards else "No alerts are active."
    )
    return " ".join(sentences)
