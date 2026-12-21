# AgentWeather release readiness

**Status on 21 December 2026: released to `main`, with one approved security exception.** The
production Feature Store and Model Registry are loaded. One security finding is still open, and only
Hopsworks can fix it; the owner approved the release with it. The full audit is in
[PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md).

## Release checklist

| # | Item | Status |
|---|---|---|
| 1 | Lint and full test suite pass | **Done**: 368 passed, 2 skipped, 94% coverage |
| 2 | Tests pass inside the Docker image | **Done**: 357 passed, 13 skipped by design |
| 3 | Images build, run as non-root and contain no `.env` | **Done** |
| 4 | Compose stack serves the API and all dashboard pages | **Done**: 12 endpoints, 7 pages, no errors |
| 5 | Live data, AI text and Hopsworks work | **Done**: see "Verified live" |
| 6 | Alerts and drift detection measured on unseen data | **Done**: [alerts](evaluation/alerts.md), [drift](evaluation/drift.md) |
| 7 | Dependency audit passes | **Open**: `fsspec` (below). Released under an exception the owner approved |
| 8 | `lint-test` and `docker` pass on PR #16 | **Done** |
| 9 | Merged into `dev`, promoted to `staging` and `main` | **Done**, 21 December, with the owner's approval |
| 10 | Production Feature Store and Model Registry loaded | **Done**, 21 December |
| 11 | Both workflows run from `main` | **Done** when started by hand, 21 December: ingest and agents; training in 31 minutes. Scheduled runs not yet seen |
| 12 | Dashboard deployed and its URL published | Owner: needs a Streamlit Community Cloud account ([guide](DEPLOYMENT.md#4-dashboard-on-streamlit-community-cloud)) |
| 13 | Old `GH_DISPATCH_TOKEN` deleted and revoked | Secret **deleted**, 21 December. Owner: revoke the token; no branch reads it |

## After the release

Branch `fix/remaining-issues` closes four more issues: the blend gets a share for each hour ahead
(M1), every alert rule is tested through the agents (L6), Hopsworks writes are retried (L13), and
the Hopsworks host is always passed (L14). Tests: 382 passed, 2 skipped. It is not merged: the
required dependency audit fails on `fsspec`, as on every pull request since the release.

## Verified live (15 to 21 December 2026)

- **Ingest:** every source answered on 21 December. After the computer had been off for 5 days, one
  run recovered 124 of 124 missing hours.
- **Production Hopsworks:** 77,167 raw rows, 26,052 feature hours from 1 January 2024, 25,832 label
  rows and all logs, read back without duplicates. The 8 models in service are registered. An ingest
  and an agent run against production worked; the agent run loaded every model from the registry
  and stored 192 forecasts. One earlier attempt failed on a temporary Hopsworks storage error and
  worked when repeated.
- **Agents:** 192 forecasts per run, each with confidence and typical error; alerts for three
  audiences; daily report. Inside Docker as well.
- **Groq, free plan only:** 51 of 51 calls succeeded, median 1.4 seconds. No paid model is ever
  called; without a confirmed free plan the agents use templates.

## Security: the `fsspec` finding

`pip-audit` reports `PYSEC-2026-4217` for `fsspec 2025.10.0`: code execution when a program opens a
hostile Kerchunk reference file. The fix is in `fsspec 2026.6.0`.

Hopsworks needs `fsspec<2025.12.0`. This holds for every release up to 5.3.1 (17 December 2026) and
for its `main` branch, checked on 21 December. Installing the fixed `fsspec` anyway would break the
package's declared requirements; ignoring the finding would hide it. Neither is done.

AgentWeather never opens reference files, which lowers the practical risk. On 21 December 2026 the
owner approved one release with the finding open. For that release only, `dependency-audit` was
removed from the required checks; it was required again straight after the merge into `main`.
The audit itself was never changed and still fails on every run.

The finding is closed when either of these happens:

1. Hopsworks releases a version that allows `fsspec>=2026.6.0`; or
2. the owner approves replacing the Hopsworks client with another supported and tested integration.

## Repository settings

| Setting | Value |
|---|---|
| Required checks on `dev`, `staging`, `main` | `lint-test`, `docker`, `dependency-audit`; branch must be up to date |
| Rules apply to admins | Yes |
| Force pushes and branch deletion | Off |
| Secret scanning and push protection | On |
| Vulnerability alerts and Dependabot security updates | On |
| Dependabot version updates | Python (root and dashboard), GitHub Actions, Docker; into `dev` |

Because the audit is required again, later pull requests cannot be merged until the finding is
fixed, or until the owner approves another exception.

## Secrets and variables

Set in GitHub without exposing their values; see [DEPLOYMENT.md](DEPLOYMENT.md) for the full list.
The workflows use their own short-lived GitHub token for retraining requests and drift issues, so no
personal token is needed.
