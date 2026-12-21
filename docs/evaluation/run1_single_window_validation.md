# Training run 20261208T204844Z

Data: 25747 hours, hash `977ee9b21a784a6a`. Train 2024-01-01 00:00:00+00:00 .. 2026-08-10 18:00:00+00:00; validation .. 2026-10-09 18:00:00+00:00; test .. 2026-12-08 18:00:00+00:00 (walk-forward, 2 folds, refit before each). Selection uses validation only; test numbers are never used for a choice.

## aqi (US AQI) — selected: **sarimax**

| model | validation rmse | test rmse | test rmse h=1 | test rmse h=6 | test rmse h=12 | test rmse h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 37.741 | 59.441 | 20.397 | 56.266 | 69.228 | 47.308 | 0.000 |
| seasonal_persistence | 28.563 | 45.988 | 45.527 | 46.802 | 46.963 | 47.308 | 0.226 |
| climatology | 39.247 | 57.216 | 56.585 | 58.045 | 58.088 | 58.241 | 0.037 |
| ridge | 25.684 | 41.023 | 27.304 | 36.941 | 42.873 | 47.756 | 0.310 |
| gradient_boosting | 25.840 | 46.483 | 35.303 | 43.687 | 48.764 | 54.063 | 0.218 |
| random_forest | 24.658 | 41.872 | 35.267 | 40.264 | 43.945 | 47.323 | 0.296 |
| sarimax | 24.486 | 67.516 | 19.006 | 63.438 | 72.965 | 75.967 | -0.136 |
| lstm | 28.185 | 42.915 | 36.073 | 42.001 | 44.848 | 45.446 | 0.278 |

Selected model, all test metrics: {'mae': 46.4723385287854, 'r2': 0.02145707225409932, 'n': 10316, 'mape': 24.23375168815661}

## temperature_c (°C) — selected: **gradient_boosting**

| model | validation rmse | test rmse | test rmse h=1 | test rmse h=6 | test rmse h=12 | test rmse h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 4.016 | 4.891 | 1.212 | 5.011 | 6.426 | 1.234 | 0.000 |
| seasonal_persistence | 1.431 | 1.228 | 1.212 | 1.233 | 1.234 | 1.234 | 0.749 |
| climatology | 2.569 | 2.718 | 2.687 | 2.732 | 2.736 | 2.758 | 0.444 |
| ridge | 1.231 | 1.027 | 0.922 | 0.957 | 0.969 | 1.192 | 0.790 |
| gradient_boosting | 1.210 | 0.993 | 0.919 | 0.949 | 0.936 | 1.102 | 0.797 |
| random_forest | 1.279 | 1.073 | 1.051 | 1.032 | 1.029 | 1.176 | 0.781 |
| sarimax | 1.677 | 1.288 | 0.665 | 1.229 | 1.331 | 1.324 | 0.737 |
| lstm | 1.419 | 1.066 | 1.020 | 1.042 | 1.071 | 1.139 | 0.782 |

Selected model, all test metrics: {'mae': 0.6933221722077239, 'r2': 0.9488199277418153, 'n': 10316}

## precip_mm (mm/h) — selected: **random_forest**

| model | validation rmse | test rmse | test rmse h=1 | test rmse h=6 | test rmse h=12 | test rmse h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 0.917 | 0.193 | 0.247 | 0.110 | 0.111 | 0.115 | 0.000 |
| seasonal_persistence | 0.861 | 0.263 | 0.390 | 0.115 | 0.115 | 0.115 | -0.366 |
| climatology | 0.665 | 0.186 | 0.274 | 0.089 | 0.089 | 0.089 | 0.037 |
| ridge | 0.646 | 0.191 | 0.253 | 0.109 | 0.113 | 0.120 | 0.009 |
| gradient_boosting | 0.659 | 0.202 | 0.277 | 0.097 | 0.110 | 0.129 | -0.047 |
| random_forest | 0.640 | 0.191 | 0.252 | 0.100 | 0.103 | 0.103 | 0.008 |
| lstm | 0.811 | 0.217 | 0.337 | 0.101 | 0.094 | 0.125 | -0.125 |

Selected model, all test metrics: {'mae': 0.04653361086646496, 'r2': -0.0663895996905044, 'n': 10316}

## rain_probability (probability) — selected: **random_forest**

| model | validation brier | test brier | test brier h=1 | test brier h=6 | test brier h=12 | test brier h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 0.179 | 0.052 | 0.046 | 0.046 | 0.056 | 0.061 | 0.000 |
| seasonal_persistence | 0.156 | 0.058 | 0.062 | 0.060 | 0.060 | 0.061 | -0.119 |
| climatology | 0.110 | 0.032 | 0.037 | 0.030 | 0.030 | 0.030 | 0.388 |
| ridge | 0.099 | 0.030 | 0.033 | 0.026 | 0.028 | 0.029 | 0.430 |
| gradient_boosting | 0.100 | 0.030 | 0.034 | 0.027 | 0.027 | 0.029 | 0.432 |
| random_forest | 0.096 | 0.029 | 0.031 | 0.025 | 0.028 | 0.029 | 0.438 |
| lstm | 0.105 | 0.031 | 0.035 | 0.028 | 0.029 | 0.030 | 0.396 |

Selected model, all test metrics: {'roc_auc': 0.8699595028627287, 'accuracy': 0.9669445521519969, 'n': 10316}

## humidity_pct (%) — selected: **gradient_boosting**

| model | validation rmse | test rmse | test rmse h=1 | test rmse h=6 | test rmse h=12 | test rmse h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 19.622 | 20.043 | 4.391 | 20.671 | 26.316 | 6.435 | 0.000 |
| seasonal_persistence | 7.095 | 6.431 | 6.344 | 6.417 | 6.402 | 6.435 | 0.679 |
| climatology | 10.314 | 6.660 | 6.683 | 6.621 | 6.632 | 6.648 | 0.668 |
| ridge | 6.167 | 5.769 | 4.804 | 5.257 | 5.733 | 6.607 | 0.712 |
| gradient_boosting | 5.843 | 5.421 | 4.491 | 5.145 | 5.441 | 5.860 | 0.730 |
| random_forest | 6.292 | 5.723 | 5.561 | 5.560 | 5.593 | 6.047 | 0.714 |
| sarimax | 7.194 | 5.738 | 2.458 | 5.231 | 6.070 | 6.618 | 0.714 |
| lstm | 7.052 | 5.549 | 5.005 | 5.493 | 5.504 | 5.871 | 0.723 |

Selected model, all test metrics: {'mae': 4.021679732516195, 'r2': 0.8714420657173135, 'n': 10316, 'mape': 6.364881604367799}

## uv_index (index) — selected: **gradient_boosting**

| model | validation rmse | test rmse | test rmse h=1 | test rmse h=6 | test rmse h=12 | test rmse h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 3.178 | 1.908 | 0.555 | 2.159 | 2.266 | 0.349 | 0.000 |
| seasonal_persistence | 0.356 | 0.396 | 0.445 | 0.348 | 0.349 | 0.349 | 0.793 |
| climatology | 0.400 | 0.367 | 0.396 | 0.334 | 0.336 | 0.337 | 0.808 |
| ridge | 0.354 | 0.371 | 0.412 | 0.310 | 0.323 | 0.348 | 0.806 |
| gradient_boosting | 0.341 | 0.315 | 0.364 | 0.236 | 0.252 | 0.287 | 0.835 |
| random_forest | 0.341 | 0.355 | 0.427 | 0.273 | 0.286 | 0.312 | 0.814 |
| sarimax | 0.629 | 0.759 | 0.239 | 0.943 | 0.852 | 0.473 | 0.602 |
| lstm | 0.401 | 0.342 | 0.349 | 0.291 | 0.298 | 0.308 | 0.821 |

Selected model, all test metrics: {'mae': 0.09856007315804954, 'r2': 0.9463009257555588, 'n': 10316}

## wind_speed_ms (m/s) — selected: **ridge**

| model | validation rmse | test rmse | test rmse h=1 | test rmse h=6 | test rmse h=12 | test rmse h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 1.000 | 0.788 | 0.448 | 0.732 | 0.815 | 0.869 | 0.000 |
| seasonal_persistence | 0.946 | 0.837 | 0.851 | 0.865 | 0.866 | 0.869 | -0.061 |
| climatology | 0.824 | 0.659 | 0.675 | 0.675 | 0.671 | 0.670 | 0.164 |
| ridge | 0.727 | 0.614 | 0.526 | 0.595 | 0.630 | 0.676 | 0.221 |
| gradient_boosting | 0.757 | 0.604 | 0.490 | 0.594 | 0.625 | 0.666 | 0.234 |
| random_forest | 0.759 | 0.632 | 0.552 | 0.615 | 0.651 | 0.704 | 0.199 |
| sarimax | 0.790 | 0.658 | 0.437 | 0.643 | 0.685 | 0.695 | 0.165 |
| lstm | 0.881 | 0.692 | 0.621 | 0.740 | 0.737 | 0.694 | 0.122 |

Selected model, all test metrics: {'mae': 0.4690701886891994, 'r2': 0.14402163169304794, 'n': 10316}

## wind_dir_deg (°) — selected: **random_forest**

| model | validation angular_mae | test angular_mae | test angular_mae h=1 | test angular_mae h=6 | test angular_mae h=12 | test angular_mae h=24 | test skill vs persistence |
|---|---|---|---|---|---|---|---|
| persistence | 69.858 | 58.455 | 22.491 | 54.847 | 64.295 | 61.357 | 0.000 |
| seasonal_persistence | 59.445 | 59.234 | 58.574 | 60.315 | 60.828 | 61.357 | -0.013 |
| climatology | 70.624 | 60.328 | 59.003 | 62.250 | 62.464 | 61.953 | -0.032 |
| ridge | 55.305 | 48.699 | 37.415 | 47.473 | 49.241 | 55.420 | 0.167 |
| gradient_boosting | 56.774 | 47.073 | 27.098 | 44.433 | 51.019 | 56.551 | 0.195 |
| random_forest | 53.610 | 48.330 | 36.872 | 46.479 | 51.741 | 55.660 | 0.173 |
| lstm | 58.535 | 55.875 | 45.724 | 55.913 | 57.577 | 60.054 | 0.044 |

Selected model, all test metrics: {'n': 10316}
