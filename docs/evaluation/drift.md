# Data drift check: quality

Written by `python scripts/evaluate_drift.py`. Each of the last 52 weeks
(2025-12-16 to 2026-12-15) was judged with only the
history before it. Limit: 2.5 standard deviations from an
ordinary week of the season.

## Weeks as they were (nothing broken)

| What | Result |
|---|---|
| Signals flagged | 10 of 416 (2.4%) |
| Weeks with at least one flagged signal (logged only) | 8 of 52 |
| Weeks with 3 or more (retraining requested) | 1 of 52 |

## Weeks with a known fault added

| Fault for one week | Detected |
|---|---|
| Air quality index reads 60% too low | 100% |
| Air quality index reads 100 too high | 29% |
| Temperature in °F instead of °C | 100% |
| Temperature reads 8 °C too high | 94% |
| Temperature reads 5 °C too high | 71% |
| Humidity reads 30 points too high | 67% |
| Wind in km/h instead of m/s | 100% |
| Pressure reads 15 hPa too high | 100% |
| UV index reads 70% too low | 100% |
| Air quality sensor stuck on one value | 100% |
| Temperature sensor stuck on one value | 100% |
| Humidity sensor stuck on one value | 100% |
| Wind sensor stuck on one value | 100% |
| Rain sensor stuck on one value | 6% |

A fault smaller than the city's own week-to-week variation cannot be told from weather by
this check. Model drift (recent forecast error against validation error) and the range,
freshness and missing-value checks cover part of that gap. The limit was chosen on this same
year, so expect slightly more false alarms on new data.
