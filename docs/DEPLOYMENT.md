# Deployment guide

AgentWeather runs on three free managed services: Hopsworks (data and models), GitHub Actions
(schedules) and Streamlit Community Cloud (dashboard).

**The dependency audit is red** because of one finding in a package Hopsworks requires. The owner
approved deploying with it on 21 December 2026; see
[RELEASE_READINESS.md](RELEASE_READINESS.md#security-the-fsspec-finding).

## 1. Credentials

Never commit these. Locally they go in `.env`; in GitHub they are repository **secrets**.

| Secret | Where to get it | Used by |
|---|---|---|
| `HOPSWORKS_API_KEY` | Hopsworks → Account settings → API keys | Ingestion, training, agents, dashboard |
| `OPENWEATHER_API_KEY` | openweathermap.org → My API keys | Ingestion |
| `AQICN_API_TOKEN` | aqicn.org/data-platform/token | Ingestion |
| `GROQ_API_KEY` | console.groq.com → API keys | Agents, dashboard assistant |

Repository **variables** (not secret): `CITY_NAME`, `CITY_LAT`, `CITY_LON`, `TIMEZONE`,
`HOPSWORKS_PROJECT`, `LLM_MODEL`, `LLM_FALLBACK_MODEL`. Optional: `HOPSWORKS_HOST`,
`VISIBILITY_TIMEOUT_SECONDS`, `DELAY_GRACE_HOURS`.

The Drift Agent needs no GitHub secret. The workflows pass it the run's own token, which may only
start workflows and open issues in this repository, and expires when the run ends. A
`GH_DISPATCH_TOKEN` secret from an earlier setup was deleted on 21 December 2026. Revoke the token
itself at GitHub → Settings → Developer settings → Personal access tokens, and remove any copy from
a local `.env`.

Set a secret without showing it in the terminal history:

```bash
gh secret set HOPSWORKS_API_KEY      # prompts for the value
gh variable set CITY_NAME --body "Lahore"
```

To replace a leaked or old key: create the new key at the provider, run `gh secret set` again,
update `.env` and the dashboard host, then delete the old key at the provider.

Before any AI call, the app confirms that the Groq key is on the free plan, which is rate limited
and never billed (`python -m agentweather.cli check-groq`). On any other plan, and without
`GROQ_API_KEY` the agents use their standard templates.

## 2. First load of the Feature Store

Done on 21 December 2026: the history from 1 January 2024, all logs and the 8 models in service were
copied into the production project. For a new project:

On Windows, security policy can block a Hopsworks client library, so these commands use Docker.

```bash
docker compose build pipeline
export FEATURE_STORE_BACKEND=hopsworks       # PowerShell: $env:FEATURE_STORE_BACKEND = "hopsworks"
docker compose run --rm -e FEATURE_STORE_BACKEND pipeline check-hopsworks
docker compose run --rm -e FEATURE_STORE_BACKEND pipeline backfill --start 2024-01-01 --end 2026-12-31
docker compose run --rm -e FEATURE_STORE_BACKEND pipeline ingest
docker compose run --rm -e FEATURE_STORE_BACKEND pipeline train
docker compose run --rm -e FEATURE_STORE_BACKEND pipeline agent-run
```

The backfill stops 5 days before today, and the first `ingest` fills those 5 days.

## 3. Scheduled workflows

GitHub runs schedules and manual starts only for workflow files on the default branch (`main`).
After the release reaches `main`:

1. Actions → Feature pipeline → Run workflow → `check-hopsworks`.
2. Run it again with `ingest` and check the agent step.
3. Actions → Training pipeline → Run workflow → `fast`, then `full`.

| Workflow | Runs |
|---|---|
| Feature pipeline | Minute 5 of every hour: ingest, then agents. Daily at 01:25 UTC: fill gaps |
| Training pipeline | Daily at 02:30 UTC, and when the Drift Agent asks |

## 4. Dashboard on Streamlit Community Cloud

1. Sign in at share.streamlit.io with the GitHub account that owns the repository.
2. Create app → this repository, branch `main`, main file `dashboard/app.py`, Python 3.13.
   It installs `dashboard/requirements.txt`.
3. Under Advanced settings → Secrets, add top-level keys (they become environment variables):

   ```toml
   FEATURE_STORE_BACKEND = "hopsworks"
   HOPSWORKS_PROJECT = "..."
   HOPSWORKS_API_KEY = "..."
   CITY_NAME = "Lahore"
   TIMEZONE = "Asia/Karachi"
   GROQ_API_KEY = "..."
   LLM_MODEL = "openai/gpt-oss-120b"
   LLM_FALLBACK_MODEL = "openai/gpt-oss-20b"
   ```

4. Open every page once, then put the URL in the README.

The assistant page is public. Each session has 10 questions, and all visitors together get
`ASSISTANT_DAILY_CALLS` (40) AI calls a day; the rest of the free plan stays reserved for reports
and alerts. Leave `GROQ_API_KEY` out to answer from stored data only.

## 5. API and dashboard with Docker

`docker compose up --build -d api dashboard` serves the dashboard at http://127.0.0.1:8501 and the
API at http://127.0.0.1:8000/docs. Both listen on this computer only. The API has no login, so put
an authenticated proxy in front of it before exposing it.

## 6. After deployment

| Check | Healthy |
|---|---|
| Dashboard → Forecast | "Updated" is less than 2 hours ago |
| Dashboard → Alerts and agents | AI calls succeed; failures fall back to templates |
| Dashboard → Drift | Input checks pass; few signals; a retraining request is followed by a training run and a GitHub issue |
| Actions → Feature pipeline | Green. A red agent step means a measure had no forecast; its log names the measure |
| `python -m agentweather.cli check-gaps --days 30` | "no gaps" |

**Roll back:** revert the release commit on `main`. Feature groups are versioned and writes are
upserts, so older code keeps working with the same data. To return to an earlier model, delete the
newest version of `agentweather_<target>` in the Hopsworks Model Registry; the highest remaining
version is used.
