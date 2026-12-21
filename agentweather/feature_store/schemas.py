"""Feature group specifications and schema validation.

Every frame is validated against its spec before it is written: exact column set,
fixed dtypes, non-null unique primary keys and UTC on-the-hour event times. A
mismatch raises `SchemaError` and nothing is written.

The `weather_features` columns are derived from `build_features()` itself, so the
spec cannot drift from the code that produces the data.

Versioning. Rows already served are never rewritten, so a change to a schema *or* to
how values are computed must go into a new version. `SCHEMA_FINGERPRINTS` freezes
every feature group's columns and the feature view's feature/label lists per version,
and `TRANSFORM_FINGERPRINTS` freezes the output of the feature transformation on a
fixed input (tests/test_feature_store_schemas.py). Tests fail when either changes
until a new version is added (old entries stay, so history is never silently rewritten):
* feature columns or values change → bump WEATHER_FEATURES and WEATHER_FV
* label columns or values change   → bump WEATHER_TARGETS and WEATHER_FV
* raw / log columns change          → bump that group
"""

import hashlib
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from agentweather.features.engineering import TARGET_SOURCES, build_features, feature_columns
from agentweather.features.schema import (
    OBSERVATION_COLS,
    POLLUTANT_COLS,
    QUALITY_COLS,
    TS,
    WEATHER_COLS,
)

# Column kinds and the pandas dtype each is cast to before writing
_DTYPES = {"float": "float64", "int": "int64", "bool": "bool", "string": "object"}


class SchemaError(ValueError):
    """A frame does not match its feature group spec."""


@dataclass(frozen=True)
class FeatureGroupSpec:
    name: str
    version: int
    primary_key: tuple[str, ...]
    event_time: str
    columns: tuple[tuple[str, str], ...]  # (name, kind)
    description: str

    @property
    def column_names(self) -> list[str]:
        return [c for c, _ in self.columns]

    def kind(self, column: str) -> str:
        return dict(self.columns)[column]

    def with_suffix(self, suffix: str) -> "FeatureGroupSpec":
        """Same schema under another name (integration tests write to *_test groups)."""
        return replace(self, name=f"{self.name}{suffix}")


@dataclass(frozen=True)
class FeatureViewSpec:
    name: str
    version: int
    features: tuple[str, ...]
    labels: tuple[str, ...]
    # Returned with training/inference data but never used as model inputs
    helper_columns: tuple[str, ...]

    def with_suffix(self, suffix: str) -> "FeatureViewSpec":
        return replace(self, name=f"{self.name}{suffix}")


def _kind_of(series: pd.Series) -> str:
    if isinstance(series.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(series):
        return "timestamp"
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        return "float"
    return "string"


def _built_sample() -> pd.DataFrame:
    """build_features() on a tiny synthetic frame: the source of truth for columns."""
    ts = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
    frame = pd.DataFrame({TS: ts, **{c: [1.0, 1.0] for c in OBSERVATION_COLS}})
    frame["imputed_flags"] = np.zeros(2, dtype=np.int64)
    return build_features(frame)


_SAMPLE = _built_sample()
TARGET_COLS = [f"target_{name}" for name in TARGET_SOURCES]
FEATURE_COLS = feature_columns(_SAMPLE)

_QUALITY_KINDS = {
    "window_hours": "int",
    "window_missing_hours": "int",
    "window_delayed_hours": "int",
    "window_complete": "bool",
    "run_mode": "string",
    "computed_at": "timestamp",
}
assert set(_QUALITY_KINDS) == set(QUALITY_COLS)


def _feature_columns() -> tuple[tuple[str, str], ...]:
    cols = [(c, _kind_of(_SAMPLE[c])) for c in _SAMPLE.columns if c not in TARGET_COLS]
    return tuple(cols) + tuple((c, _QUALITY_KINDS[c]) for c in QUALITY_COLS)


RAW_OBSERVATIONS = FeatureGroupSpec(
    name="raw_observations",
    version=1,
    primary_key=("source", TS),
    event_time=TS,
    columns=(
        ("source", "string"),
        (TS, "timestamp"),
        *((c, "float") for c in WEATHER_COLS + POLLUTANT_COLS + ["aqi_aqicn"]),
        ("run_id", "string"),
        ("ingested_at", "timestamp"),
    ),
    description="Per-source hourly observations as parsed from each API (before fusion).",
)

WEATHER_FEATURES = FeatureGroupSpec(
    name="weather_features",
    version=1,
    primary_key=(TS,),
    event_time=TS,
    columns=_feature_columns(),
    description=(
        "Fused, imputed and engineered features per UTC hour. Written once per hour; "
        "window_* columns record how complete the 7-day raw window was."
    ),
)

WEATHER_TARGETS = FeatureGroupSpec(
    name="weather_targets",
    version=1,
    primary_key=(TS,),
    event_time=TS,
    columns=(
        (TS, "timestamp"),
        ("target_ts", "timestamp"),
        *((c, "float") for c in TARGET_COLS),
        ("target_imputed_flags", "int"),
        ("computed_at", "timestamp"),
    ),
    description="Labels for feature hour ts: observations at ts + 24 h. Written 24 h later.",
)

INGESTION_LOG = FeatureGroupSpec(
    name="ingestion_log",
    version=1,
    primary_key=("run_id",),
    event_time="run_hour",
    columns=(
        ("run_id", "string"),
        ("run_hour", "timestamp"),
        ("mode", "string"),
        ("range_start", "timestamp"),
        ("range_end", "timestamp"),
        ("started_at", "timestamp"),
        ("finished_at", "timestamp"),
        ("source_status", "string"),
        ("rows_raw", "int"),
        ("rows_features", "int"),
        ("rows_targets", "int"),
        ("window_missing_hours", "int"),
        ("window_delayed_hours", "int"),
        ("visibility_latency_s", "float"),
        ("visibility_timed_out", "bool"),
        ("status", "string"),
    ),
    description="One row per pipeline run: source status, rows written, window quality, "
    "and write-to-read visibility latency.",
)

FORECASTS = FeatureGroupSpec(
    name="forecasts",
    version=2,  # v2 adds confidence and typical_error
    primary_key=("run_id", "metric", "target_ts"),
    event_time="target_ts",
    columns=(
        ("run_id", "string"),
        ("metric", "string"),
        ("target_ts", "timestamp"),
        ("horizon", "int"),
        ("value", "float"),
        ("confidence", "string"),  # high, medium, low or unknown (training/confidence.py)
        ("typical_error", "float"),  # mean absolute error at this horizon; empty for rain chance
        ("forecast_at", "timestamp"),
        ("model", "string"),
        ("model_version", "string"),
        ("shared_state", "string"),
    ),
    description="Forecast Ledger: immutable model predictions and shared agent state.",
)

ALERTS = FeatureGroupSpec(
    name="alerts",
    version=1,
    primary_key=("alert_id",),
    event_time="created_at",
    columns=(
        ("alert_id", "string"),
        ("created_at", "timestamp"),
        ("metric", "string"),
        ("level", "string"),
        ("audience", "string"),
        ("message", "string"),
        ("rule_id", "string"),
    ),
    description="Rule-triggered weather alerts, by severity and audience.",
)

WEATHER_REPORTS = FeatureGroupSpec(
    name="weather_reports",
    version=1,
    primary_key=("report_id",),
    event_time="created_at",
    columns=(
        ("report_id", "string"),
        ("created_at", "timestamp"),
        ("text", "string"),
        ("model", "string"),
        ("fallback", "bool"),
    ),
    description="Generated daily weather reports and fallback status.",
)

AGENT_CALL_LOG = FeatureGroupSpec(
    name="agent_call_log",
    version=2,  # v2 adds token usage and the free-plan limits left
    primary_key=("call_id",),
    event_time="called_at",
    columns=(
        ("call_id", "string"),
        ("called_at", "timestamp"),
        ("agent", "string"),
        ("prompt", "string"),
        ("response", "string"),
        ("latency_ms", "float"),
        ("status", "string"),
        ("model", "string"),
        ("prompt_tokens", "int"),
        ("completion_tokens", "int"),
        ("requests_left", "int"),  # today, for this model; -1 = not reported
        ("tokens_left", "int"),  # this minute, for this model; -1 = not reported
    ),
    description="Every LLM call with prompt, response, latency, tokens, model and status.",
)

AGENT_FAILURE_LOG = FeatureGroupSpec(
    name="agent_failure_log",
    version=1,
    primary_key=("call_id",),
    event_time="failed_at",
    columns=(
        ("call_id", "string"),
        ("failed_at", "timestamp"),
        ("agent", "string"),
        ("error_type", "string"),
        ("message", "string"),
        ("fallback_used", "bool"),
    ),
    description="Failed LLM calls and whether deterministic fallback was used.",
)

DRIFT_LOG = FeatureGroupSpec(
    name="drift_log",
    version=2,  # v2: data drift scores have a new meaning (monitoring/drift.py)
    primary_key=("event_id",),
    event_time="observed_at",
    columns=(
        ("event_id", "string"),
        ("observed_at", "timestamp"),
        ("metric", "string"),
        ("drift_type", "string"),
        ("score", "float"),
        ("threshold", "float"),
        ("action_taken", "string"),
    ),
    description="Data and model drift events, thresholds, and actions.",
)

MODEL_EVALUATIONS = FeatureGroupSpec(
    name="model_evaluations",
    version=1,
    primary_key=("run_id", "target", "model"),
    event_time="trained_at",
    columns=(
        ("run_id", "string"),
        ("trained_at", "timestamp"),
        ("target", "string"),
        ("model", "string"),
        ("selected", "bool"),
        ("production_ready", "bool"),
        ("primary_metric", "string"),
        ("validation_score", "float"),
        ("validation_relative", "float"),
        ("test_score", "float"),
        ("test_skill", "float"),
        ("rmse", "float"),
        ("mae", "float"),
        ("r2", "float"),
    ),
    description="Scores of every candidate model in every training run.",
)

MODEL_EXPLANATIONS = FeatureGroupSpec(
    name="model_explanations",
    version=1,
    primary_key=("run_id", "target"),
    event_time="trained_at",
    columns=(
        ("run_id", "string"),
        ("trained_at", "timestamp"),
        ("target", "string"),
        ("model", "string"),
        ("payload", "string"),
    ),
    description="SHAP explanation (JSON) of each selected model's latest forecast.",
)

OBSERVABILITY_GROUPS = (
    FORECASTS,
    ALERTS,
    WEATHER_REPORTS,
    AGENT_CALL_LOG,
    AGENT_FAILURE_LOG,
    DRIFT_LOG,
    MODEL_EVALUATIONS,
    MODEL_EXPLANATIONS,
)

FEATURE_GROUPS = (
    RAW_OBSERVATIONS,
    WEATHER_FEATURES,
    WEATHER_TARGETS,
    INGESTION_LOG,
    *OBSERVABILITY_GROUPS,
)

WEATHER_FV = FeatureViewSpec(
    name="weather_fv",
    version=1,
    features=tuple(FEATURE_COLS),
    labels=tuple(TARGET_COLS),
    helper_columns=("window_complete", "imputed_flags", "target_imputed_flags"),
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def schema_fingerprint(spec: FeatureGroupSpec | FeatureViewSpec) -> str:
    if isinstance(spec, FeatureViewSpec):
        parts = [*spec.features, "|", *spec.labels, "|", *spec.helper_columns]
        return _digest("\n".join(parts))
    return _digest("\n".join(f"{name}:{kind}" for name, kind in spec.columns))


# (name, version) -> fingerprint. Add an entry for each new version; never edit one.
SCHEMA_FINGERPRINTS: dict[tuple[str, int], str] = {
    ("raw_observations", 1): "27f9f5fdf3e67c0d",
    ("weather_features", 1): "3fee13bac8023676",
    ("weather_targets", 1): "99d85c2ad18ba1c0",
    ("ingestion_log", 1): "716cb85f48d9e6b4",
    ("forecasts", 1): "a125298431577176",
    ("forecasts", 2): "852e89900dd2d957",
    ("alerts", 1): "affee56d891a5d5e",
    ("weather_reports", 1): "db7020ed8b99de8e",
    ("agent_call_log", 1): "46039d56446e8337",
    ("agent_call_log", 2): "7854e4e3ca8b1f24",
    ("agent_failure_log", 1): "c2765eaeec76f549",
    ("drift_log", 1): "06aa7b10d769c500",
    ("drift_log", 2): "06aa7b10d769c500",
    ("model_evaluations", 1): "3c7220854c97de23",
    ("model_explanations", 1): "4baf31c636850580",
    ("weather_fv", 1): "06ccd00ae388dd74",
}

# weather_features version -> fingerprint of build_features() values on the fixed
# fixture in tests/test_feature_store_schemas.py (catches value-only changes).
TRANSFORM_FINGERPRINTS: dict[int, str] = {1: "9c679aaa5b25aa17"}


# Physically possible ranges; raw values outside become missing (then imputed).
RANGES: dict[str, tuple[float | None, float | None]] = {
    "temperature_c": (-60.0, 60.0),
    "humidity_pct": (0.0, 100.0),
    "precip_mm": (0.0, 500.0),
    "wind_speed_ms": (0.0, 115.0),
    "wind_dir_deg": (0.0, 360.0),
    "uv_index": (0.0, 20.0),
    "pressure_hpa": (850.0, 1100.0),
    "cloud_pct": (0.0, 100.0),
    "aqi_aqicn": (0.0, 999.0),
    **{c: (0.0, None) for c in POLLUTANT_COLS},
}


def null_out_of_range(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Set physically impossible raw values to NaN; returns the count per column."""
    out = df.copy()
    nulled: dict[str, int] = {}
    for col, (lo, hi) in RANGES.items():
        if col not in out:
            continue
        values = pd.to_numeric(out[col], errors="coerce")
        bad = pd.Series(False, index=out.index)
        if lo is not None:
            bad |= values < lo
        if hi is not None:
            bad |= values > hi
        if bad.any():
            nulled[col] = int(bad.sum())
            out.loc[bad, col] = np.nan
    return out, nulled


def validate(df: pd.DataFrame, spec: FeatureGroupSpec) -> pd.DataFrame:
    """Return `df` cast to the spec's columns and dtypes, or raise SchemaError."""
    missing = [c for c in spec.column_names if c not in df.columns]
    extra = [c for c in df.columns if c not in spec.column_names]
    if missing or extra:
        raise SchemaError(f"{spec.name}: missing columns {missing}, unexpected columns {extra}")

    out = df[spec.column_names].copy().reset_index(drop=True)
    for col, kind in spec.columns:
        s = out[col]
        if kind == "timestamp":
            out[col] = pd.to_datetime(s, utc=True)
        elif kind in ("int", "bool"):
            if s.isna().any():
                raise SchemaError(f"{spec.name}.{col}: {kind} column has missing values")
            out[col] = s.astype(_DTYPES[kind])
        elif kind == "float":
            out[col] = pd.to_numeric(s, errors="raise").astype("float64")
        else:
            out[col] = s.astype(object).where(s.notna(), None)

    for key in spec.primary_key:
        if out[key].isna().any():
            raise SchemaError(f"{spec.name}: primary key column {key} has missing values")
    if out.duplicated(list(spec.primary_key)).any():
        raise SchemaError(f"{spec.name}: duplicate primary keys {list(spec.primary_key)}")
    event = out[spec.event_time]
    if event.isna().any() or (event != event.dt.floor("h")).any():
        raise SchemaError(f"{spec.name}.{spec.event_time}: event times must be whole UTC hours")
    return out
