# Blend with the current value

Written by `python scripts/evaluate_blend.py --cache DIR`. 2,049 forecasts, one every
3 hours, from 2025-12-26 to 2026-12-21, without the
days on which training validated the models. Every model was refitted each 30 days on
earlier data only. Each blend was chosen on the year before
(2024-12-31 to 2025-12-26).

Error by hour ahead: RMSE in the target's unit; Brier score for the rain chance. Lower is
better. *No change* repeats the value observed at the forecast time.

Forecasts start at 00, 03, 06, 09, 12, 15, 18, 21:00 UTC. On winter days OpenWeather, the first source of
air quality, often drops by 60 to 150 index points from 06:00 to 07:00 UTC, so the error one hour
ahead depends on these start hours. Compare ways of forecasting within one table, not across runs.

| Target | Forecast | 1 h | 6 h | 24 h | All 24 hours |
|---|---|---|---|---|---|
| aqi | model alone | 32.8 | 38.6 | 49.8 | 42.3 |
| aqi | no change | 22.4 | 45.6 | 49.5 | 48.3 |
| aqi | one decaying share | 20.5 | 35.9 | 48.2 | 39.8 |
| aqi | share per hour | 20.6 | 35.3 | 46.8 | 39.5 |
| temperature_c | model alone | 1.49 | 1.58 | 1.92 | 1.69 |
| temperature_c | no change | 1.26 | 5.17 | 2.12 | 5.15 |
| temperature_c | one decaying share | 0.999 | 1.56 | 1.92 | 1.66 |
| temperature_c | share per hour | 0.985 | 1.56 | 1.93 | 1.66 |
| humidity_pct | model alone | 6.95 | 7.93 | 9.42 | 8.46 |
| humidity_pct | no change | 5.03 | 21.1 | 10.5 | 21 |
| humidity_pct | one decaying share | 4.35 | 7.92 | 9.42 | 8.34 |
| humidity_pct | share per hour | 4.31 | 7.92 | 9.45 | 8.34 |
| uv_index | model alone | 0.41 | 0.462 | 0.481 | 0.457 |
| uv_index | no change | 0.797 | 3.26 | 0.498 | 2.92 |
| uv_index | one decaying share | 0.391 | 0.462 | 0.481 | 0.457 |
| uv_index | share per hour | 0.404 | 0.462 | 0.473 | 0.459 |
| wind_speed_ms | model alone | 0.649 | 0.84 | 0.878 | 0.818 |
| wind_speed_ms | no change | 0.611 | 1.07 | 1.13 | 1.08 |
| wind_speed_ms | one decaying share | 0.543 | 0.861 | 0.887 | 0.83 |
| wind_speed_ms | share per hour | 0.549 | 0.845 | 0.927 | 0.836 |
| rain_probability | model alone | 0.0666 | 0.0603 | 0.0629 | 0.0645 |
| rain_probability | no change | 0.0717 | 0.125 | 0.106 | 0.122 |
| rain_probability | one decaying share | 0.056 | 0.0605 | 0.0629 | 0.0641 |
| rain_probability | share per hour | 0.056 | 0.0606 | 0.0625 | 0.0641 |
| precip_mm | model alone | 0.524 | 0.602 | 0.615 | 0.597 |
| precip_mm | no change | 0.693 | 0.815 | 0.825 | 0.829 |
| precip_mm | one decaying share | 0.53 | 0.602 | 0.615 | 0.597 |
| precip_mm | share per hour | 0.53 | 0.602 | 0.615 | 0.597 |
