"""Deterministic weather hazard rules and audience templates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AlertRule:
    rule_id: str
    metric: str
    operator: str
    threshold: float
    level: str
    unit: str

    def matches(self, value: float) -> bool:
        if self.operator == ">":
            return value > self.threshold
        if self.operator == ">=":
            return value >= self.threshold
        if self.operator == "<":
            return value < self.threshold
        raise ValueError(f"unsupported alert operator: {self.operator}")


ALERT_RULES = (
    AlertRule("aqi_unhealthy", "aqi", ">", 150.0, "high", "US AQI"),
    AlertRule("extreme_heat", "temperature_c", ">", 40.0, "high", "°C"),
    AlertRule("extreme_cold", "temperature_c", "<", -10.0, "high", "°C"),
    AlertRule("heavy_precipitation", "precip_mm", ">", 10.0, "high", "mm/h"),
    AlertRule("rain_likely", "rain_probability", ">=", 0.6, "moderate", "probability"),
    AlertRule("high_humidity", "humidity_pct", ">", 90.0, "moderate", "%"),
    AlertRule("low_humidity", "humidity_pct", "<", 20.0, "moderate", "%"),
    AlertRule("extreme_uv", "uv_index", ">=", 8.0, "high", "index"),
    AlertRule("strong_wind", "wind_speed_ms", ">", 17.0, "high", "m/s"),
)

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


def template_alert(
    metric: str, value: float, unit: str, target_time: str, audience: str, rule_id: str
) -> str:
    if audience not in AUDIENCES:
        raise ValueError(f"unsupported alert audience: {audience}")
    return (
        f"{metric} is forecast at {value:g} {unit} for {target_time} UTC "
        f"({rule_id}). This alert is for {audience.replace('_', ' ')}."
    )


def template_report(forecasts: list[dict], alerts: list[dict], city: str) -> str:
    if not forecasts:
        return f"No verified forecast values are available for {city}."
    peaks = {}
    for row in forecasts:
        metric = row["metric"]
        value = float(row["value"])
        if metric not in peaks or abs(value) > abs(float(peaks[metric]["value"])):
            peaks[metric] = row
    summaries = [
        f"{name}: {float(row['value']):g} {METRIC_UNITS.get(name, '')} at {row['target_ts']}"
        for name, row in sorted(peaks.items())
    ]
    alert_count = len(alerts)
    return (
        f"{city} 24-hour weather summary. Forecast values: "
        + "; ".join(summaries)
        + f". Active audience-specific alerts: {alert_count}."
    )
