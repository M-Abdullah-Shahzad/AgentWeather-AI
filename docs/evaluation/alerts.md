# Alert quality

Written by `python scripts/evaluate_alerts.py`. 1,108 forecasts, one every 3 hours, over
periods the models had not seen: 2025-12-26 to 2026-01-16, 2026-03-27 to 2026-04-17, 2026-06-26 to 2026-07-17, 2026-09-25 to 2026-10-16, 2026-10-16 to 2026-11-15, 2026-11-15 to 2026-12-15.

*Precision*: how often an alert was right. *Recall*: how many real hazards were announced.
"Next 24 h" asks whether the hazard happens at any time in the forecast; "exact hour" asks
for the right hour. `n/a`: the hazard was never forecast (precision) or never happened
(recall).

| Hazard | Rule | Model | Forecasts with the hazard | Precision, next 24 h | Recall, next 24 h | Precision, exact hour | Recall, exact hour |
|---|---|---|---|---|---|---|---|
| Unhealthy air | > 150 US AQI | gradient_boosting | 84% | 97% | 88% | 91% | 89% |
| Extreme heat | > 40 °C | gradient_boosting | 1% | 100% | 12% | 0% | 0% |
| Extreme cold | < -10 °C | gradient_boosting | 0% | n/a | n/a | n/a | n/a |
| Heavy rain | > 10 mm/h | ridge | 1% | n/a | 0% | n/a | 0% |
| Rain likely | >= 0.6 probability | random_forest | 35% | n/a | 0% | n/a | 0% |
| High humidity | > 90 % | gradient_boosting | 42% | 87% | 65% | 84% | 66% |
| Low humidity | < 20 % | gradient_boosting | 4% | 96% | 62% | 91% | 58% |
| Very high UV | >= 8 index | gradient_boosting | 6% | 57% | 17% | 55% | 14% |
| Strong wind | > 17 m/s | ridge | 0% | n/a | n/a | n/a | n/a |
