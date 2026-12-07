"""Acceptance tests 1-2: schemas match the code that produces the data; validation."""

import numpy as np
import pandas as pd
import pytest

from agentweather.feature_store import schemas as S
from agentweather.features.engineering import build_features, feature_columns
from agentweather.features.schema import OBSERVATION_COLS, QUALITY_COLS, TS


def _built(n=30):
    ts = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    frame = pd.DataFrame({TS: ts, **{c: np.linspace(1, 2, n) for c in OBSERVATION_COLS}})
    frame["imputed_flags"] = 0
    return build_features(frame)


def test_feature_group_columns_match_build_features():
    built = _built()
    expected = [c for c in built.columns if not c.startswith("target_")] + QUALITY_COLS
    assert S.WEATHER_FEATURES.column_names == expected
    assert [c for c in built.columns if c.startswith("target_")] == S.TARGET_COLS


def test_feature_list_change_requires_version_bump():
    # Fails whenever feature engineering changes: update FEATURES_FINGERPRINT and
    # bump WEATHER_FEATURES.version together (Hopsworks schemas are fixed per version).
    assert S.schema_fingerprint(S.WEATHER_FEATURES) == S.FEATURES_FINGERPRINT


def test_feature_view_uses_model_features_only():
    assert list(S.WEATHER_FV.features) == feature_columns(_built())
    banned = set(QUALITY_COLS) | {TS, "imputed_flags", "aqi_calc", "wind_dir_deg", "aqi_aqicn"}
    assert not banned & set(S.WEATHER_FV.features)
    assert not any(c.startswith("target_") for c in S.WEATHER_FV.features)
    assert list(S.WEATHER_FV.labels) == S.TARGET_COLS


def _raw(n=2):
    ts = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({c: np.nan for c in S.RAW_OBSERVATIONS.column_names}, index=range(n))
    df["source"], df[TS] = "owm_weather", ts
    df["run_id"], df["ingested_at"] = "r1", ts[-1]
    df["temperature_c"] = 20.0
    return df


def test_validate_casts_types_and_orders_columns():
    df = _raw()[list(reversed(S.RAW_OBSERVATIONS.column_names))]
    df[TS] = df[TS].dt.tz_localize(None)  # naive input is read as UTC
    out = S.validate(df, S.RAW_OBSERVATIONS)
    assert list(out.columns) == S.RAW_OBSERVATIONS.column_names
    assert str(out[TS].dt.tz) == "UTC"
    assert out["pm2_5"].dtype == "float64"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.drop(columns=["pm2_5"]), "missing columns"),
        (lambda d: d.assign(extra=1), "unexpected columns"),
        (lambda d: d.assign(source=[None, "x"]), "primary key"),
        (lambda d: d.assign(**{TS: [d[TS][0], d[TS][0]]}), "duplicate primary keys"),
        (lambda d: d.assign(**{TS: d[TS] + pd.Timedelta(5, unit="min")}), "whole UTC hours"),
    ],
)
def test_validate_rejects_bad_frames(mutate, message):
    with pytest.raises(S.SchemaError, match=message):
        S.validate(mutate(_raw()), S.RAW_OBSERVATIONS)


def test_validate_rejects_missing_int_values():
    row = {c: 0 for c in S.INGESTION_LOG.column_names}
    row.update(run_id="r", run_hour=pd.Timestamp("2026-01-01", tz="UTC"), rows_raw=None)
    with pytest.raises(S.SchemaError, match="int column has missing values"):
        S.validate(pd.DataFrame([row]), S.INGESTION_LOG)


def test_out_of_range_values_become_missing():
    df = pd.DataFrame(
        {"humidity_pct": [50.0, 140.0], "wind_dir_deg": [-5.0, 90.0], "pm2_5": [-1.0, 10.0]}
    )
    out, nulled = S.null_out_of_range(df)
    assert nulled == {"humidity_pct": 1, "wind_dir_deg": 1, "pm2_5": 1}
    assert out.isna().sum().sum() == 3
    assert out.loc[0, "humidity_pct"] == 50.0
