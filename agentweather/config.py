"""Central settings, loaded from environment variables / .env."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The six forecast targets. Precipitation has two outputs (amount + probability),
# wind has two (speed + direction), giving eight model outputs in total.
TARGETS: list[str] = [
    "aqi",
    "temperature_c",
    "precip_mm",
    "rain_probability",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_dir_deg",
]

FORECAST_HORIZON_HOURS = 24


class Settings(BaseSettings):
    """Credentials are `SecretStr`: they print as `**********` and must be read with
    `.get_secret_value()`. Blank values in `.env` (e.g. `CITY_LAT=`) count as unset."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    city_name: str = ""
    city_lat: float | None = None
    city_lon: float | None = None
    timezone: str = "UTC"

    openweather_api_key: SecretStr = SecretStr("")
    aqicn_api_token: SecretStr = SecretStr("")
    # One Call 3.0 is a separate OpenWeather subscription that needs a payment card. Off:
    # the UV index comes from Open-Meteo, which is free.
    openweather_one_call: bool = False

    # "local": Parquet files under LOCAL_DATA_DIR (no account needed); "hopsworks": the
    # managed Feature Store and Model Registry (needs HOPSWORKS_API_KEY / _PROJECT).
    feature_store_backend: Literal["local", "hopsworks"] = "local"
    local_data_dir: str = "data"

    hopsworks_api_key: SecretStr = SecretStr("")
    hopsworks_project: str = ""
    hopsworks_host: str = ""  # blank = Hopsworks Serverless (the client's default host)
    # How long an hourly run waits to see its own raw rows readable in Hopsworks.
    visibility_timeout_seconds: int = 300
    # Absent raw hours newer than this, with no readable log row, count as delayed
    # (not missing). Keep it above the usual write-to-read delay.
    delay_grace_hours: int = 6

    groq_api_key: SecretStr = SecretStr("")
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "openai/gpt-oss-20b"
    llm_timeout_seconds: int = 30
    # Assistant attempts allowed in 24 h; the rest of the free plan's 100 requests per model
    # is kept for reports and alerts
    assistant_daily_calls: int = 40

    # Standard deviations from an ordinary week of the season (monitoring/drift.py)
    data_drift_threshold: float = 2.5
    model_drift_ratio_threshold: float = 1.5
    # Data drift in this many signals at once requests retraining (model drift always does)
    data_drift_retrain_signals: int = 3
    retrain_cooldown_hours: int = 24

    # Forecasts are refused when the newest usable feature row is older than this
    max_feature_age_hours: int = 6
    # An ongoing hazard is announced once, then repeated only after this long
    alert_repeat_hours: int = 24

    # Starts the training workflow and opens the drift issue. GitHub Actions passes its own
    # short-lived token (actions: write, issues: write), so no personal token is needed.
    gh_dispatch_token: SecretStr = SecretStr("")
    gh_ref: str = "main"  # branch whose training workflow is started
    gh_repository: str = "M-Abdullah-Shahzad/AgentWeather-AI"


@lru_cache
def get_settings() -> Settings:
    return Settings()
