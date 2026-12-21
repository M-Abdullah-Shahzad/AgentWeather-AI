# AgentWeather release readiness

**Status on 21 December 2026: not releasable.** Everything that can be checked without a release
has been checked. One security finding blocks the release, and it can only be fixed by Hopsworks.
The full audit is in [PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md).

## Release checklist

| # | Item | Status |
|---|---|---|
| 1 | Lint and full test suite pass | **Done**: 368 passed, 2 skipped, 94% coverage |
| 2 | Tests pass inside the Docker image | **Done**: 357 passed, 13 skipped by design |
| 3 | Images build, run as non-root and contain no `.env` | **Done** |
| 4 | Compose stack serves the API and all dashboard pages | **Done**: 12 endpoints, 7 pages, no errors |
| 5 | Live data, AI text and Hopsworks work | **Done**: see "Verified live" |
| 6 | Alerts and drift detection measured on unseen data | **Done**: [alerts](evaluation/alerts.md), [drift](evaluation/drift.md) |
| 7 | Dependency audit passes | **Blocked**: `fsspec` (below) |
| 8 | Required checks pass on PR #16 | **Blocked** by item 7 |
| 9 | Owner approves the merge into `dev`, then `staging` and `main` | Waiting for items 7 and 8 |
| 10 | Production Feature Store loaded; both workflows have run from `main` | After item 9 |
| 11 | Dashboard deployed and its URL published | After item 10; needs the owner's Streamlit account |
| 12 | Old `GH_DISPATCH_TOKEN` deleted and revoked | Owner action; the code no longer uses it |

## Verified live (15 to 21 December 2026)

- **Ingest:** every source answered on 21 December. After the computer had been off for 5 days, one
  run recovered 124 of 124 missing hours.
- **Agents:** 192 forecasts per run, each with confidence and typical error; alerts for three
  audiences; daily report. Inside Docker as well.
- **Groq, free plan only:** 51 of 51 calls succeeded, median 1.4 seconds. No paid model is ever
  called; without a confirmed free plan the agents use templates.
- **Hopsworks:** test tables and a test model only, deleted afterwards. See the audit, section 5.
- **Not yet live:** the scheduled workflows, the retraining request and the drift issue on GitHub,
  because GitHub runs scheduled workflows only from `main`.

## Security: the `fsspec` finding

`pip-audit` reports `PYSEC-2026-4217` for `fsspec 2025.10.0`: code execution when a program opens a
hostile Kerchunk reference file. The fix is in `fsspec 2026.6.0`.

Hopsworks needs `fsspec<2025.12.0`. This holds for every release up to 5.3.1 (17 December 2026) and
for its `main` branch, checked on 21 December. Installing the fixed `fsspec` anyway would break the
package's declared requirements; ignoring the finding would hide it. Neither is done.

AgentWeather never opens reference files, which lowers the practical risk. The vulnerable package
is still installed, so the audit fails, and it will keep failing until one of these happens:

1. Hopsworks releases a version that allows `fsspec>=2026.6.0`; or
2. the owner approves replacing the Hopsworks client with another supported and tested integration.

The audit runs as its own CI job, `dependency-audit`. `dev`, `staging` and `main` require it, together
with `lint-test` and `docker`. Admins are bound by the same rule. Pull requests cannot be merged
while the audit fails.

## Repository settings

| Setting | Value |
|---|---|
| Required checks on `dev`, `staging`, `main` | `lint-test`, `docker`, `dependency-audit`; branch must be up to date |
| Rules apply to admins | Yes |
| Force pushes and branch deletion | Off |
| Secret scanning and push protection | On |
| Vulnerability alerts and Dependabot security updates | On |
| Dependabot version updates | Python (root and dashboard), GitHub Actions, Docker; into `dev` |

## Secrets and variables

Set in GitHub without exposing their values; see [DEPLOYMENT.md](DEPLOYMENT.md) for the full list.
The workflows use their own short-lived GitHub token for retraining requests and drift issues, so no
personal token is needed.
