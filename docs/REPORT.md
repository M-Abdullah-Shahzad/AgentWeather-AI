# AgentWeather: project report

AgentWeather forecasts air quality, temperature, rain, humidity, UV and wind for Lahore over the
next 24 hours. It collects data every hour, trains and compares models every day, and runs four
agents that forecast, warn, write a report and watch for drift.

**In short**

- Seven of the eight models beat every simple baseline on the last 60 days. Rain amount does not and
  is marked low confidence.
- On days the models had never seen, alerts announced 93% of unhealthy-air periods, 88% of extreme
  heat and 68% of rain. Heavy rain cannot be forecast reliably.
- The system runs on Hopsworks and GitHub Actions and was released on 21 December 2026. One
  required package has a known vulnerability that Hopsworks does not yet let us fix (section 7).

## 1. Data sources

| Data | Source | Why |
|---|---|---|
| Pollutants, live and past | OpenWeather Air Pollution | Free history from 2020 |
| Weather, live and past | Open-Meteo | Free; OpenWeather charges for weather history |
| UV index | Open-Meteo | OpenWeather's UV service needs a payment card |
| Gaps in weather | OpenWeather current weather | Second source if Open-Meteo is down |
| Station air quality | AQICN | No history, so it cannot train a model. It checks the calculated index |

The history covers every hour from 1 January 2024: 25,925 hours with no gaps, duplicates or
impossible values.

**One definition of air quality.** The target is the US EPA index calculated from pollutant
concentrations, in training and live. This matters: for the same hours, the two pollution sources
differ by about 60 index points. Both pipelines therefore use the sources in the same order.

Limits of the index used here: it is calculated from single hours rather than the official 24-hour
average, and it stops at 500. About 10% of hours are at that cap, so the worst smog all looks alike.

## 2. Missing values

Only past values are used to fill gaps, so training data is filled exactly as live data is.

| Gap | Rule |
|---|---|
| Up to 3 hours | Repeat the last value |
| 3 to 24 hours | Temperature, humidity, UV and pollutants: the value 24 hours earlier. Wind, pressure and cloud: the last value. Rain: left empty |
| Longer | Left empty; the rows are not used for training |

Filled values are marked, and a filled value is never used as a training label. After an outage,
the next run fetches up to 8 days of missing hours.

## 3. What the data shows

The full analysis is in [notebooks/eda.ipynb](../notebooks/eda.ipynb).

- Air quality is above 150 (unhealthy) in about 6 of 10 hours. November to February averages about
  2.5 times the summer level.
- Temperature, humidity and UV repeat daily, so "the same hour yesterday" is hard to beat.
- It rains in few hours, and yesterday's rain says almost nothing about today's.
- Temperatures below -10 °C and wind above 17 m/s have not occurred since 2024.

![Average by month for each measure](eda/seasonality_month.png)

## 4. Models

Each of the 8 outputs has its own model, chosen from SARIMAX, ridge regression, random forest,
gradient boosting and an LSTM, and from three simple baselines: no change, the same hour yesterday,
and the monthly average for that hour.

**How a model is chosen**

1. Four validation periods are spread over the year, so one season cannot decide alone. Each model
   learns only from data before the period it is scored on.
2. The score is the error divided by the error of assuming no change.
3. The last 60 days are the test. They are never used to choose anything.
4. A new model replaces the current one only if it scores better.

**Design choices that mattered**

- Models learn the *change* from the same hour yesterday, because tree models cannot predict levels
  they have never seen.
- One model covers all 24 hours, so it was weak at the next hour. It is now blended with the current
  value, with a share chosen for each hour ahead: high for the next hour, lower later.
- Rain has two models: how likely and how much. Wind direction is learned as two components, so
  359° and 1° are neighbours.

**Results on the test period**

Test period: 16 October to 15 December 2026, all 24 hours ahead together.

| Output | Model | Error (RMSE) | MAE | R² | Better than no change | Confidence |
|---|---|---|---|---|---|---|
| Air quality index | Gradient boosting | 38.7 | 25.9 | 0.80 | 27% | High |
| Temperature | Gradient boosting | 0.91 °C | 0.66 | 0.97 | 81% | High |
| Humidity | Gradient boosting | 5.95 points | 4.26 | 0.85 | 69% | High |
| UV index | Gradient boosting | 0.26 | 0.09 | 0.95 | 85% | High |
| Chance of rain | Random forest | Brier score 0.030 | – | – | 41% | Medium |
| Wind speed | Gradient boosting | 0.53 m/s | 0.41 | 0.14 | 21% | Low |
| Wind direction | Ridge | 46° mean error | – | – | 17% | Low |
| Rain amount | Ridge | 0.117 mm/h | 0.05 | −0.37 | 5% | Low: failed the readiness check |

Humidity and UV kept their earlier models, because the new ones did not score better on validation
(0.387 against 0.385, and 0.1824 against 0.1815; lower is better).

*Better than no change* compares the error with assuming that nothing changes. Confidence is shown
with every forecast: high when the model explains at least 75% of the variation, medium from 40%,
low below that or when it fails the readiness checks (see `agentweather/training/confidence.py`).

**Effect of the blend**

Error on 2,049 forecasts between December 2025 and December 2026, each made by a model trained on
earlier data only; the blend was chosen on the year before
([evaluation/blend.md](evaluation/blend.md)). One hour ahead:

| Output | Model alone | One decaying share | Share per hour | No change |
|---|---|---|---|---|
| Air quality index | 32.8 | **20.5** | 20.6 | 22.4 |
| Temperature, °C | 1.49 | 0.999 | **0.985** | 1.26 |
| Humidity, points | 6.95 | 4.35 | **4.31** | 5.03 |
| Wind speed, m/s | 0.649 | **0.543** | 0.549 | 0.611 |
| Chance of rain (Brier score) | 0.0666 | **0.056** | **0.056** | 0.0717 |
| Rain amount, mm/h | **0.524** | 0.53 | 0.53 | 0.693 |

Both blends beat "no change" one hour ahead for every output. The share per hour is the method from
21 December. In an earlier replay of the year, whose forecasts started at other hours, one decaying
share was worse than "no change" for air quality (11.7 against 10.5) and the share per hour was not
(10.4). Over all 24 hours the two methods differ by less than 1%.

The humidity model in service predates the blend. The registry now replaces a model trained by an
older method with the same model trained the current way, so the next training run on `main` brings
the blend to humidity.

SHAP explanations for each tree and linear model are on the dashboard page "Why this forecast".

## 5. Agents

| Agent | What it does | Uses AI |
|---|---|---|
| Forecast | Runs the 8 models and stores 192 forecasts with confidence and typical error | No |
| Alert | Applies the hazard rules and writes to three audiences | For wording only |
| Weather Report | Writes the daily report, and another after a new alert | Yes |
| Drift | Compares live data and recent errors with the past; starts retraining and opens a GitHub issue | No |

If one model cannot be used, the other measures still go out, and the dashboard names the missing one.

### Alert quality

Measured on 2,071 forecasts from 20 December 2025 to 15 December 2026. Days used to choose model
settings are left out.

| Hazard | Happened in | Alerts that were right | Hazards announced | Announced without early warning levels |
|---|---|---|---|---|
| Unhealthy air | 77% | 90% | 93% | 81% |
| Extreme heat | 7% | 83% | 88% | 80% |
| Rain | 40% | 76% | 68% | 6% |
| High humidity | 33% | 61% | 77% | 56% |
| Low humidity | 14% | 72% | 72% | 53% |
| Very high UV | 14% | 70% | 76% | 54% |
| Heavy rain | 2% | 50% | **6%** | 0% |

More hazards are announced at the price of more false alarms, most clearly for high humidity. The
general rain alert was active before 78% of heavy rain. Extreme cold and strong wind cannot be tested
on real events: since 1940 Lahore's coldest night was −1.1 °C and its strongest hourly wind 12.4 m/s.
Tests check that every rule warns just past its trigger and not just short of it.

Forecasts are averages of what may happen, so they rarely reach extreme values. With alerts set at
the hazard limit itself, rain was almost never announced. Each alert now warns at a less extreme
forecast, chosen on one year and measured on the next. Details:
[evaluation/alerts.md](evaluation/alerts.md).

### Drift detection

Each of the last 52 weeks was judged as if it were live ([details](evaluation/drift.md)).

- **False alarms:** 2.4% of signals were flagged. One week in 52 would have requested retraining.
- **Detected:** stuck air-quality, temperature, humidity and wind sensors, and wrong units, in every
  week tested. A thermometer reading 8 °C too high: 94% of weeks.
- **Weak:** air quality reading 100 points too high is caught in 29% of weeks, because smog alone
  moves it that much. A stuck rain sensor looks like a dry spell.

### AI calls

Text comes from Groq's free plan only. The app checks the plan before calling, and otherwise uses
standard templates.

All 51 calls from 15 to 21 December succeeded, with a typical response time of 1.4 seconds and about
25,000 tokens in total. Earlier attempts failed because Groq had retired the models first chosen; the
standard templates were used instead.

Air-quality categories, compass directions and times are worked out in code and given to the model.
An alert whose numbers differ from the verified ones is discarded.

## 6. Problems found and fixed

| Problem | Effect | Fix |
|---|---|---|
| Live and training data used different pollution sources | Air-quality forecasts were off by more than 150 points | One source order everywhere |
| Model names contained a character Hopsworks rejects | No model could be registered | New names, tested live |
| scikit-learn was not pinned | Saved models could not be loaded in Docker | Every dependency is locked in `constraints.txt` |
| An outage left hours without features | Forecasts stopped for a day | Missing hours are fetched and rebuilt |
| Alerts waited for the hazard limit itself | Rain alerts almost never fired | Warning levels chosen on past data |
| The drift check compared a week with its whole season | Large shifts went unnoticed | Season and daily cycle removed, spread checked |
| One broken model stopped the run | No forecast at all | The other measures continue |
| The AI named the wrong air-quality category and wind direction | Misleading text | Facts computed in code, numbers checked |

## 7. Known limits

- **Security:** Hopsworks requires a version of `fsspec` with a known vulnerability, and no Hopsworks
  release allows the fixed one. The automatic check stays red. The owner approved the release with
  this finding open, because AgentWeather never opens the files it concerns. See
  [RELEASE_READINESS.md](RELEASE_READINESS.md).
- **Heavy rain** cannot be forecast with this data. The models see that it will rain, not how hard,
  so the heavy-rain alert catches 6% of cases. The general rain alert was active before 78% of them.
  Open-Meteo's numerical weather forecasts, issued a day ahead, were tested as well: they catch 45%
  of heavy rain, but only about one warning in four comes true.
- **Air quality** in the source data often drops by 60 to 150 points between 06:00 and 07:00 UTC on
  winter days. It comes from OpenWeather, the first source, and limits forecasts near that hour.
- **Wind** is only slightly predictable here.
- The public dashboard is not deployed yet.

## 8. Testing

| Check | Result (21 December 2026) |
|---|---|
| Lint | Pass |
| Unit and integration tests | 382 passed, 2 skipped, 94% coverage (368 in the release) |
| Tests inside the Docker image | 357 passed, 13 skipped (files and packages the image leaves out) |
| Docker | Builds; runs as non-root without secrets inside; API and all 7 dashboard pages work |
| Live run | Ingest, agents with Groq, Hopsworks test tables and model registry |
| Dependency audit | Fails on `fsspec` only (section 7) |

Every fixed defect has a regression test. The full results are in
[PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md).
