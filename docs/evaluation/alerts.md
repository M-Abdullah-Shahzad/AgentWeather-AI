# Alert quality

Written by `python scripts/evaluate_alerts.py`. 2,071 forecasts, one every 3 hours, from
2025-12-20 to 2026-12-15. Every model was refitted each
30 days on earlier data only. Left out are the days on which training validated the models,
because the model settings were chosen on them.

*Precision*: how often an alert was right. *Recall*: how many real hazards were announced.
Both ask whether the hazard happens at any time in the next 24 hours. `n/a`: no alert was
given (precision) or the hazard never happened (recall).

| Hazard | Hazard limit | Warns at a forecast of | Hazard happened | Precision | Recall | Precision without trigger | Recall without trigger |
|---|---|---|---|---|---|---|---|
| Unhealthy air | > 150 US AQI | 130 US AQI | 77% | 90% | 93% | 97% | 81% |
| Extreme heat | > 40 °C | 39.5 °C | 7% | 83% | 88% | 89% | 80% |
| Extreme cold | < -10 °C | -10 °C | 0% | n/a | n/a | n/a | n/a |
| Heavy rain | > 10 mm/h | 3 mm/h | 2% | 50% | 6% | n/a | 0% |
| Rain | rain in the hour | 0.1 probability | 40% | 76% | 68% | 100% | 6% |
| High humidity | > 90 % | 86 % | 33% | 61% | 77% | 82% | 56% |
| Low humidity | < 20 % | 24 % | 14% | 72% | 72% | 93% | 53% |
| Very high UV | >= 8 index | 7.5 index | 14% | 70% | 76% | 89% | 54% |
| Strong wind | > 17 m/s | 17 m/s | 0% | n/a | n/a | n/a | n/a |

Heavy rain is beyond these models: they forecast that it will rain, not how hard. The general
rain alert was active for 78% of the forecasts that were followed by heavy rain.

## How the triggers were chosen

A model forecasts the average of what may happen, so its values rarely reach the extremes the
weather reaches. Each alert therefore warns at a less extreme forecast, chosen for the best
balance of precision and recall (F1 score), among those right at least half the time, on the
year before the table above
(2024-12-25 to 2025-12-20). At least 20
forecasts with the hazard were needed.

| Hazard | Forecasts with the hazard | Best trigger | F1 score |
|---|---|---|---|
| Unhealthy air | 2217 | 130 US AQI | 0.91 |
| Extreme heat | 244 | 39.5 °C | 0.79 |
| Extreme cold | 0 | none: too few to choose from | – |
| Heavy rain | 83 | 3 mm/h | 0.09 |
| Rain | 979 | 0.1 probability | 0.77 |
| High humidity | 1165 | 86 % | 0.82 |
| Low humidity | 480 | 24 % | 0.80 |
| Very high UV | 294 | 7.5 index | 0.64 |
| Strong wind | 0 | none: too few to choose from | – |
