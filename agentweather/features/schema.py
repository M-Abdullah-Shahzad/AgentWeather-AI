"""Canonical column names shared by ingestion, fusion and feature engineering."""

TS = "ts"  # UTC timestamp floored to the hour

# Weather observations
WEATHER_COLS = [
    "temperature_c",
    "humidity_pct",
    "precip_mm",
    "wind_speed_ms",
    "wind_dir_deg",
    "uv_index",
    "pressure_hpa",
    "cloud_pct",
]

# Pollutant concentrations, all in µg/m³
POLLUTANT_COLS = ["pm2_5", "pm10", "o3", "no2", "so2", "co"]

# EPA AQI from concentrations, AQICN station AQI, and the target `aqi` (= aqi_calc)
AQI_COLS = ["aqi_calc", "aqi_aqicn", "aqi"]

OBSERVATION_COLS = WEATHER_COLS + POLLUTANT_COLS + AQI_COLS

# Bookkeeping stored with each feature row (Feature Store); never model inputs.
# window_*: how complete the 7-day raw window was when the row was computed.
QUALITY_COLS = [
    "window_hours",
    "window_missing_hours",
    "window_delayed_hours",
    "window_complete",
    "run_mode",
    "computed_at",
]

# A rain hour is one with at least this much precipitation
RAIN_THRESHOLD_MM = 0.1
