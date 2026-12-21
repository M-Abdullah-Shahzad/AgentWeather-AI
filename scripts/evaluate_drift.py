"""Does the data drift check notice real changes without crying wolf?

Every week of the last year is judged as if it were the live week, using only the history
before it: first as it was (an alarm is a false alarm, since nothing was broken), then with
a known change added (no alarm is a miss).

    python scripts/evaluate_drift.py            # writes docs/evaluation/drift.md
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentweather.config import get_settings  # noqa: E402
from agentweather.feature_store.factory import open_store  # noqa: E402
from agentweather.feature_store.schemas import WEATHER_FEATURES  # noqa: E402
from agentweather.features.engineering import BASE_COLS  # noqa: E402
from agentweather.monitoring.drift import seasonal_data_drift  # noqa: E402
from agentweather.training.dataset import prepare  # noqa: E402

WEEKS = 52
CHANGES = {
    "Air quality index reads 60% too low": ("aqi", lambda s: s * 0.4),
    "Air quality index reads 100 too high": ("aqi", lambda s: (s + 100).clip(upper=500)),
    "Temperature in °F instead of °C": ("temperature_c", lambda s: s * 1.8 + 32),
    "Temperature reads 8 °C too high": ("temperature_c", lambda s: s + 8),
    "Temperature reads 5 °C too high": ("temperature_c", lambda s: s + 5),
    "Humidity reads 30 points too high": ("humidity_pct", lambda s: (s + 30).clip(upper=100)),
    "Wind in km/h instead of m/s": ("wind_speed_ms", lambda s: s * 3.6),
    "Pressure reads 15 hPa too high": ("pressure_hpa", lambda s: s + 15),
    "UV index reads 70% too low": ("uv_index", lambda s: s * 0.3),
    **{
        f"{name} sensor stuck on one value": (column, lambda s: s * 0 + s.iloc[0])
        for name, column in (
            ("Air quality", "aqi"),
            ("Temperature", "temperature_c"),
            ("Humidity", "humidity_pct"),
            ("Wind", "wind_speed_ms"),
            ("Rain", "precip_mm"),
        )
    },
}


def main() -> None:
    settings = get_settings()
    frame = prepare(open_store(settings).read(WEATHER_FEATURES))[BASE_COLS]
    week, start, end = pd.Timedelta(7, unit="D"), frame.index.min(), frame.index.max()

    def judge(data: pd.DataFrame, now: pd.Timestamp, columns: list[str]):
        return seasonal_data_drift(
            data, columns, now, start, end, settings.data_drift_threshold
        )[0]

    alarms, judged, found = [], 0, dict.fromkeys(CHANGES, 0)
    for i in range(WEEKS):
        now = end - i * week
        history = frame[frame.index <= now]
        results = judge(history, now, BASE_COLS)
        judged += len(results)
        alarms.append(sum(r.drifted for r in results))
        for name, (column, change) in CHANGES.items():
            broken = history[[column]].copy()
            live = broken.index > now - week
            broken.loc[live, column] = change(broken.loc[live, column])
            found[name] += any(r.drifted for r in judge(broken, now, [column]))
    any_signal = sum(a > 0 for a in alarms)
    retrained = sum(a >= settings.data_drift_retrain_signals for a in alarms)
    signals = settings.data_drift_retrain_signals
    rows = "\n".join(f"| {name} | {100 * n / WEEKS:.0f}% |" for name, n in found.items())
    text = f"""# Data drift check: quality

Written by `python scripts/evaluate_drift.py`. Each of the last {WEEKS} weeks
({end - (WEEKS - 1) * week - week:%Y-%m-%d} to {end:%Y-%m-%d}) was judged with only the
history before it. Limit: {settings.data_drift_threshold:g} standard deviations from an
ordinary week of the season.

## Weeks as they were (nothing broken)

| What | Result |
|---|---|
| Signals flagged | {sum(alarms)} of {judged} ({100 * sum(alarms) / judged:.1f}%) |
| Weeks with at least one flagged signal (logged only) | {any_signal} of {WEEKS} |
| Weeks with {signals} or more (retraining requested) | {retrained} of {WEEKS} |

## Weeks with a known fault added

| Fault for one week | Detected |
|---|---|
{rows}

A fault smaller than the city's own week-to-week variation cannot be told from weather by
this check. Model drift (recent forecast error against validation error) and the range,
freshness and missing-value checks cover part of that gap. The limit was chosen on this same
year, so expect slightly more false alarms on new data.
"""
    (ROOT / "docs" / "evaluation" / "drift.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
