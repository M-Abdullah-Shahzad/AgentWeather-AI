# AgentWeather AI: project audit report

**First audit:** 15 December 2026. **Updated:** 21 December 2026, after the completion phase.
**Covers:** the release of 21 December 2026 (PR #16, promoted from `dev` through `staging` to
`main`) and the production Hopsworks project.
**Method:** the full test suite, lint, the dependency audit, Docker builds and container tests,
live runs against every provider, a replay of two years of forecasts, and GitHub settings.

Labels: **Verified** (seen working in this audit), **Unverified** (not exercised), **Blocked**
(cannot be done until something outside the project changes).

---

## Executive summary

**Verdict: the application is complete, tested and released, with one approved security
exception.** One required package has a known vulnerability, and Hopsworks does not allow the fixed
version. The owner approved the release with it open.

- **Completion: 94%** of the assignment's requirements (32 complete, 3 partial, 1 missing, of 36).
  It was 83% on 15 December. The missing item is the public dashboard, which needs the owner's
  Streamlit account.
- **Production:** Hopsworks holds the full history from January 2024, all logs and the 8 models in
  service. The code is on `main`, where GitHub runs the hourly and daily workflows.
- **Issues:** of the 28 open on 15 December, **23 are fixed** and 5 remain. Three new issues were
  found. **8 are open:** 1 Critical, 0 High, 3 Medium, 4 Low. The 10 issues fixed locally before the
  audit are now committed.
- **Tests:** 368 passed, 0 failed, 2 skipped, 94% coverage. Lint is clean. In Docker: 357 passed,
  13 skipped (files and packages the image leaves out on purpose).
- **Alerts now work on unseen data.** Rain is announced 68% of the time (it was 6%), unhealthy air
  93%, extreme heat 88%.
- **Drift detection now sees large shifts.** A thermometer 8 °C too high is caught in 94% of weeks,
  a stuck sensor in every week; ordinary weeks raise 2.4% false signals.
- **Merges are guarded by settings.** `dev`, `staging` and `main` require the lint and test,
  Docker and dependency-audit checks. The audit requirement was lifted for this one release only,
  with the owner's approval, and restored after it.

---

## 1. Completion

### Against the assignment

A complete item counts 1, a partial item 0.5: (32 + 1.5) / 36 = **94%** (93.75%). Counting only
complete items gives 89%.

| # | Requirement | Status | Evidence or gap |
|---|---|---|---|
| 1 | Fetch weather and pollutants (OpenWeather, AQICN) | Complete | Live ingest on 21 Dec: all sources answered |
| 2 | Fuse and time-align sources | Complete | One row per hour, no duplicates |
| 3 | Documented imputation | Complete | Tests; report section 2 |
| 4 | Time and derived features | Complete | Tests |
| 5 | Features and raw data in Hopsworks | Complete | Production loaded 21 Dec: 77,167 raw rows, 26,052 feature hours, 25,832 label rows; read back without duplicates |
| 6 | Run hourly | Partial | On `main` since 21 Dec; complete once the scheduled runs are seen succeeding |
| 7 | Backfill with the same pipeline | Complete | 1 Jan 2024 to today. After a 5-day outage, 124 of 124 hours were recovered on 21 Dec |
| 8 | Targets 24 hours ahead | Complete | 25,807 label rows |
| 9 | Newest 24 hours used for forecasting only | Complete | Tests |
| 10 | Train from the Feature Store | Complete | Full run on 16 Dec, 25,914 hours |
| 11 | Three model families | Complete | SARIMAX, scikit-learn models, LSTM |
| 12 | Time-based split | Complete | Four validation periods, 60-day test |
| 13 | Compare with the value 24 hours ago | Complete | Every model, every output |
| 14 | RMSE, MAE, R² | Complete | Brier score and angle error where those suit better |
| 15 | Model Registry with a promotion gate | Complete | Local, and live on Hopsworks on 21 Dec |
| 16 | Train daily and on drift | Partial | On `main` since 21 Dec. A full run takes about 45 minutes here against a 300-minute limit; first runner result pending |
| 17 | Four agents in one graph with shared state | Complete | Live runs |
| 18 | Forecast Agent | Complete | 192 forecasts per run, each with confidence and typical error |
| 19 | Alert Agent for all six metrics | Complete | Measured on unseen data; heavy rain is weak (M13) |
| 20 | Weather Report Agent | Complete | Live reports written by Groq |
| 21 | Drift Agent detects, alerts the team, retrains | Partial | Detection measured. The GitHub issue and retraining request are tested with a stand-in, not live |
| 22 | LLM fallbacks | Complete | Backup model, then template |
| 23 | Data drift and model drift | Complete | Both implemented and measured |
| 24 | Forecast Ledger | Complete | |
| 25 | Agent call log and failure log | Complete | Includes tokens and remaining quota |
| 26 | Drift log | Complete | |
| 27 | All logs in the Feature Store | Complete | All 9 log and result tables in production |
| 28 | Dashboard on a public host | **Missing** | Ready to deploy; needs the owner's Streamlit account and the code on `main` |
| 29 | Forecasts for six metrics and the written report | Complete | |
| 30 | Agent Activity panel with alerts | Complete | |
| 31 | EDA and SHAP in the dashboard | Complete | |
| 32 | Drift events and failed agent calls | Complete | |
| 33 | EDA of each metric | Complete | Notebook and figures |
| 34 | Explainability | Complete | SHAP for all 8 outputs |
| 35 | Repository contains the automated system | Complete | Released to `main` on 21 Dec |
| 36 | Project report | Complete | [REPORT.md](REPORT.md) |

### By milestone

Each milestone is scored on five gates: **built**, **tests pass**, **seen working at runtime**,
**merged and released**, and **no open Critical or High issue**.

| Milestone | Built | Tests | Runtime | Released | No Critical/High | Progress |
|---|---|---|---|---|---|---|
| M1 Ingestion and features | Yes | Yes | Yes | Yes | Yes | 100% |
| M2 Feature Store | Yes | Yes | Yes | Yes | No (C1) | 80% |
| M3 Training | Yes | Yes | Yes | Yes | Yes | 100% |
| M4 Model registry | Yes | Yes | Yes | Yes | Yes | 100% |
| M5 Monitoring and SHAP | Yes | Yes | Yes | Yes | Yes | 100% |
| M6 Agents | Yes | Yes | Yes | Yes | Yes | 100% |
| M7 API | Yes | Yes | Yes | Yes | Yes | 100% |
| M8 Dashboard | Yes | Yes | Yes | Yes | Yes | 100% |
| M9 Automation | Yes | Yes | No | Yes | Yes | 80% |
| M10 Docker | Yes | Yes | Yes | Yes | Yes | 100% |
| M11 Release and documentation | No | Yes | No | Yes | No (C1) | 40% |

The average is **91%** (65% on 15 December). M9 counts as seen working once the scheduled runs
succeed; M11 needs the public dashboard and the closing of C1.

---

## 2. Issues

| | Critical | High | Medium | Low | Total |
|---|---|---|---|---|---|
| Open on 15 December | 1 | 3 | 12 | 12 | 28 |
| Fixed since | 0 | 3 | 10 | 10 | **23** |
| New | 0 | 0 | 1 | 2 | 3 |
| **Open now** | **1** | **0** | **3** | **4** | **8** |
| Fixed before the audit (F1–F10), now committed | 1 | 3 | 4 | 2 | 10 |

In all, 41 issues were found: 33 are fixed and 8 are open.

### Open

| ID | Severity | Issue | Why it is open |
|---|---|---|---|
| C1 | Critical | `fsspec 2025.10.0` has `PYSEC-2026-4217`. Every Hopsworks release up to 5.3.1 (17 December) and its `main` branch require `fsspec<2025.12.0`; the fix is 2026.6.0 | **Blocked** upstream. The audit stays blocking; nothing is suppressed |
| M1 | Medium | One hour ahead, two outputs are still worse than assuming no change: humidity 7.2 against 5.6, air quality 11.7 against 10.5 | **Partly fixed.** The blend took temperature, rain and wind past "no change". Humidity keeps a model from before the blend, because the new one scored 0.387 against 0.385. A refit replaces it after 30 days, by 14 January |
| M6 | Medium | The old `GH_DISPATCH_TOKEN` has full `repo` access and expires on 13 January 2027 | The code no longer uses it: workflows use their own short-lived token. **Owner action:** delete the secret and revoke the token |
| M13 | Medium | Heavy rain (> 10 mm/h) is announced in 6% of cases | **Limitation** of the data: models see that it will rain, not how hard. The general rain alert was active before 78% of heavy rain. Split from H1 |
| L6 | Low | The cold (< −10 °C) and strong-wind (> 17 m/s) alerts have never been tested on real events | **Limitation:** neither has happened since 2024 |
| L11 | Low | AQI is calculated from single hours and capped at 500 | **Limitation**, documented in the report |
| L13 | Low | A temporary Hopsworks storage error ends an agent run, because writes are not retried | Seen once on 21 Dec; the repeated run worked. The next hourly run also repeats the work |
| L14 | Low | An empty `HOPSWORKS_HOST`, which GitHub Actions and Docker Compose pass for an unset variable, stops every Hopsworks login | Found in the first run on `main`. **Worked around** by setting the repository variable; the code fix waits on branch `fix/hopsworks-empty-host` for the next merge |

### Fixed since 15 December

| ID | Issue | Fix | Check |
|---|---|---|---|
| H1 | Rain alerts were almost never raised | Each alert warns at a forecast level chosen on one year, then measured on the next | Rain recall 6% → 68%, precision 76% ([alerts.md](evaluation/alerts.md)) |
| H2 | Drift check missed large shifts | Season and daily cycle removed; weekly average and spread compared in standard deviations | +8 °C: 94% of weeks; stuck sensors: 100%; false signals 2.4% ([drift.md](evaluation/drift.md)) |
| H3 | PR #7 could merge without an audit | `dev`, `staging`, `main` require `lint-test`, `docker` and `dependency-audit` | PR #7 is now BLOCKED |
| M2 | Rain amount served without a warning | Every forecast carries confidence; the dashboard marks weak ones | Low confidence badge seen on the dashboard |
| M3 | Heat, UV and humidity alerts missed many hazards | Same as H1 | Recall: heat 88%, UV 76%, high humidity 77% |
| M4 | One broken model stopped the run | Other outputs continue; the failure is logged and shown | Test; exit code 1 tells the scheduler |
| M5 | Docker check not required | Required on all three branches | GitHub settings |
| M7 | Feature view name ignored the test suffix | Suffixed, and deleted with the test tables | Live Hopsworks test, 21 Dec |
| M8 | Drift was not reported to the team | The Drift Agent opens a GitHub issue with each retraining request | Tests with a stand-in; not yet live |
| M9 | Assistant could use up the free AI plan | 10 questions per session, 40 per day, rest kept for the agents | Tests |
| M10 | AQICN added nothing | Used as an independent check of the calculated index | `/api/v1/monitoring/quality`, Drift page |
| M11 | Documents out of date | README, plan, deployment guide, report, this audit and readiness rewritten | Review |
| M12 | No lock file | `constraints.txt` pins 227 packages for every install | Docker and CI install from it |
| L1 | Lint error | Fixed | `ruff check .` clean |
| L2 | API accepted unknown filter values | Rejected with 422 | Tests and live API |
| L3 | Every container got every secret | API and dashboard get only named settings | `docker-compose.yml` |
| L4 | Old drift events and forecasts distorted pages | New table versions for the changed data | Live store |
| L5 | Deploy button and "None" in tables | Hidden; empty cells show "–" | Screenshots |
| L7 | Low coverage in some modules | Tests added; one unused function removed | Dashboard data 72% → 95%, inference 74% → 96% |
| L8 | Dependabot partial; security updates off | Covers dashboard and Docker; vulnerability alerts and security updates on | GitHub settings |
| L9 | CPU Torch build not audited | `requirements.txt` audits the same Torch version from PyPI | Audit output |
| L10 | OpenWeather UV call always empty | Off by default (paid plan); Open-Meteo supplies UV | Live ingest |
| L12 | History page bypassed the API | Reads `/api/v1/observations` | Tests |

---

## 3. Tests and CI

| Check | Result |
|---|---|
| Lint (`ruff check .`) | **Pass** |
| Tests on this computer | **368 passed, 0 failed, 2 skipped**; 94% coverage (4,363 statements) |
| Skipped | The LSTM test (see the note below) and the live Hopsworks test, which was run separately |
| Tests in the Docker image | **357 passed, 13 skipped**: workflow files, Torch and Hopsworks credentials are not in the image by design |
| Docker | Images build; Compose files valid; runs as non-root with no `.env` inside; smoke test passes |
| Compose stack | API: all 12 endpoints return 200, wrong filters return 422. Dashboard: 7 pages, light, dark and phone, no errors |
| Dependency audit | **Fails** on C1 only, across all 227 pinned packages |
| CI on PR #16 (`43a70d5`) | `lint-test` pass (368 passed, 2 skipped, 94%); `docker` pass (357 passed in the image); `dependency-audit` **fails** on C1 only |

**Note on Torch.** Since 17 December this computer lacks the Microsoft Visual C++ runtime, so Torch
cannot load here. The local runs above treat Torch as absent, as the Docker image and CI do; only the
LSTM test is skipped. It last ran on 16 December, when Torch still loaded here: 366 passed, 1 skipped.
The training run that day included the LSTM. CI on PR #16 gives the same 368 passed, 2 skipped.

---

## 4. Data and forecasts

### Data quality (verified 21 December)

- 25,925 hours of features from 1 January 2024, no duplicates. The newest hour was 1 hour old.
- After a 5-day gap while this computer was off, one ingest recovered 124 of 124 hours.

### Model accuracy

Test period 16 October to 15 December 2026, never used to choose a model. Full table in
[REPORT.md](REPORT.md#4-models).

| Output | Model | Test error | R² | Better than no change | Confidence |
|---|---|---|---|---|---|
| Air quality | Gradient boosting | RMSE 38.7 | 0.80 | 27% | High |
| Temperature | Gradient boosting | RMSE 0.91 °C | 0.97 | 81% | High |
| Humidity | Gradient boosting | RMSE 5.95 | 0.85 | 69% | High |
| UV index | Gradient boosting | RMSE 0.26 | 0.95 | 85% | High |
| Chance of rain | Random forest | Brier 0.030 | – | 41% | Medium |
| Wind speed | Gradient boosting | RMSE 0.53 m/s | 0.14 | 21% | Low |
| Wind direction | Ridge | 46° | – | 17% | Low |
| Rain amount | Ridge | RMSE 0.117 mm/h | −0.37 | 5% | Low, not production-ready |

### Alert quality

2,071 forecasts from 20 December 2025 to 15 December 2026, each made by models refitted on earlier
data only. Days used to choose model settings are left out. Warning levels were chosen on the year
before.

| Alert | Hazard present | Precision | Recall | Recall before |
|---|---|---|---|---|
| Unhealthy air | 77% | 90% | 93% | 81% |
| Extreme heat | 7% | 83% | 88% | 80% |
| Rain | 40% | 76% | 68% | 6% |
| High humidity | 33% | 61% | 77% | 56% |
| Low humidity | 14% | 72% | 72% | 53% |
| Very high UV | 14% | 70% | 76% | 54% |
| Heavy rain | 2% | 50% | 6% | 0% |

---

## 5. Live integrations

| Service | Status | Evidence |
|---|---|---|
| OpenWeather, Open-Meteo, AQICN | Verified | Ingest on 21 Dec. OpenWeather's history service returned 504 once during the backfill test; that day was marked partial and the run continued |
| Groq | Verified | 51 of 51 calls succeeded (15–21 Dec), median 1.4 s, about 25,000 tokens. Free plan only |
| Hopsworks, test tables | Verified, 21 Dec | Model registered, a worse one refused, then downloaded and loaded; backfill; two ingests (new rows readable in 2 s) and two agent runs, the second repeating no alert; no duplicates on read-back; everything deleted afterwards |
| Hopsworks, production | Verified, 21 Dec | History, logs and 8 models loaded and read back. Ingest and an agent run that loaded every model from the registry and stored 192 forecasts (L13 seen once) |
| API and dashboard | Verified | Compose stack, 21 Dec |
| GitHub workflows, dispatch and issue | Pending | On `main` since 21 Dec; see Actions |

---

## 6. Security

| Check | Result |
|---|---|
| Dependency audit | 1 vulnerability (C1). No other finding in 227 packages |
| Secrets in the repository | None. GitHub secret scanning and push protection are on |
| Workflows | Actions pinned to commits. CI is read-only. The two pipeline workflows also get `actions: write` and `issues: write`, for the drift agent; their token is passed only to the agent step |
| Containers | Non-root, no extra privileges, only the settings each service uses |
| API | No login; listens on this computer only |
| GitHub token | Not used by the code any more; M6 |

---

## 7. What remains

1. **C1.** Blocked upstream. The owner approved this release with it open. The audit is required
   again, so later merges wait for the fix or another approved exception.
2. **Public dashboard:** deploy with the owner's Streamlit account.
3. **Scheduled runs:** confirm the hourly and daily workflows succeed on `main`.
4. **Owner actions:** delete `GH_DISPATCH_TOKEN` and revoke the token (M6); install the Visual C++
   runtime on this computer to train the LSTM locally again.

---

## Verdict

AgentWeather is **94% complete against the assignment and 91% by milestone**, and released. Of 41
issues found, **33 are fixed** and **8 remain**: one Critical issue blocked outside the project and
released under the owner's exception, three Medium (one partly fixed, one owner action, one
limitation of the data) and four Low. Alerts and drift detection, the two High-severity gaps, now
work and are measured on unseen data.

The remaining requirement is the public dashboard. C1 closes when Hopsworks allows a patched
`fsspec`, or when the owner approves a tested replacement for the Hopsworks client.
