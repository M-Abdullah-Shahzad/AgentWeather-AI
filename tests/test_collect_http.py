from datetime import date

import pandas as pd
import pytest
import requests

from agentweather.config import Settings
from agentweather.ingestion import collect, http
from agentweather.ingestion.http import ApiError

TS0 = pd.Timestamp("2026-01-01", tz="UTC")


# ---------- http.get_json ----------


class _Resp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}
        self.text = str(payload)

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    # Make tenacity's exponential backoff instant in tests
    monkeypatch.setattr(http._get.retry, "sleep", lambda _: None)


def test_get_json_ok(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(200, {"a": 1}))
    assert http.get_json("u", {}) == {"a": 1}


def test_get_json_retries_5xx_then_succeeds(monkeypatch):
    calls = iter([_Resp(503), _Resp(429), _Resp(200, {"ok": True})])
    monkeypatch.setattr(requests, "get", lambda *a, **k: next(calls))
    assert http.get_json("u", {}) == {"ok": True}


def test_get_json_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(500))
    with pytest.raises(ApiError, match="after retries"):
        http.get_json("u", {})


def test_get_json_4xx_not_retried(monkeypatch):
    calls = []

    def fake_get(*a, **k):
        calls.append(1)
        return _Resp(401, {"message": "bad key"})

    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(ApiError, match="401"):
        http.get_json("u", {})
    assert len(calls) == 1


def test_get_json_network_error_retried(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(ApiError):
        http.get_json("u", {})


# ---------- collect ----------


def _settings(**kw):
    base = dict(city_lat=1.0, city_lon=2.0, openweather_api_key="k", aqicn_api_token="t")
    base.update(kw)
    return Settings(_env_file=None, **base)


def _frame(**cols):
    return pd.DataFrame([{"ts": TS0, **cols}])


def _patch_live(monkeypatch, *, uv=5.0, aqicn_fails=False):
    monkeypatch.setattr(
        collect.openweather, "fetch_current_weather", lambda *a: _frame(temperature_c=20.0)
    )
    monkeypatch.setattr(collect.openweather, "fetch_air_pollution", lambda *a: _frame(pm2_5=9.0))
    monkeypatch.setattr(
        collect.openweather, "fetch_air_pollution_history", lambda *a: _frame(pm2_5=11.0)
    )
    monkeypatch.setattr(
        collect.openweather,
        "fetch_uv_onecall",
        lambda *a: None if uv is None else _frame(uv_index=uv),
    )
    monkeypatch.setattr(collect.openmeteo, "fetch_current_uv", lambda *a: _frame(uv_index=3.0))
    monkeypatch.setattr(
        collect.openmeteo, "fetch_recent_weather", lambda *a: _frame(temperature_c=18.0)
    )
    monkeypatch.setattr(
        collect.openmeteo, "fetch_recent_air_quality", lambda *a: _frame(pm2_5=40.0)
    )

    def aqicn_feed(*a):
        if aqicn_fails:
            raise ApiError("AQICN down")
        return _frame(aqi_aqicn=55.0)

    monkeypatch.setattr(collect.aqicn, "fetch_feed", aqicn_feed)


def test_collect_live_all_ok(monkeypatch):
    _patch_live(monkeypatch)
    c = collect.collect_live(_settings(openweather_one_call=True))
    assert c.status == {
        "owm_weather": "ok",
        "owm_air": "ok",
        "owm_air_history": "ok",
        "owm_uv": "ok",
        "openmeteo_weather": "ok",
        "openmeteo_air": "ok",
        "aqicn": "ok",
    }
    assert len(c.frames) == 7
    # Priority order: OpenWeather first, Open-Meteo after it, AQICN last
    assert list(c.status) == [
        "owm_weather",
        "owm_air",
        "owm_air_history",
        "owm_uv",
        "openmeteo_weather",
        "openmeteo_air",
        "aqicn",
    ]
    assert set(c.raw["aqicn"]["source"]) == {"aqicn"}


def test_live_and_recovered_hours_use_the_pollution_source_models_are_trained_on(monkeypatch):
    from agentweather.pipelines import core

    _patch_live(monkeypatch)
    asked = []

    def history(lat, lon, key, start, end):
        asked.append((start, end))
        return _frame(pm2_5=11.0)

    monkeypatch.setattr(collect.openweather, "fetch_air_pollution_history", history)
    now = pd.Timestamp(TS0)
    for hours, run in (
        (collect.LIVE_OVERLAP_HOURS, lambda: collect.collect_live(_settings(), now)),
        (30, lambda: collect.collect_recent(_settings(), now, 30)),
    ):
        c = run()
        assert asked[-1] == (now - pd.Timedelta(hours, unit="h"), now)
        raw, _ = core.raw_rows(c, "run", now)
        fused = core.fuse_raw(raw)
        assert fused["pm2_5"].tolist() == [11.0]  # not Open-Meteo's 40 or the spot 9
        assert fused["temperature_c"].tolist() == [18.0]  # the archive's provider
    keyless = collect.collect_recent(_settings(openweather_api_key=""), now, 30)
    assert list(keyless.status) == ["openmeteo_weather", "openmeteo_air"]


def test_collect_live_uv_falls_back_to_openmeteo(monkeypatch):
    _patch_live(monkeypatch, uv=None)
    c = collect.collect_live(_settings(openweather_one_call=True))
    assert c.status["owm_uv"] == "empty"
    assert c.status["openmeteo_uv"] == "ok"


def test_the_paid_uv_subscription_is_never_called_unless_switched_on(monkeypatch):
    _patch_live(monkeypatch)

    def not_allowed(*a):
        raise AssertionError("One Call needs a payment card")

    monkeypatch.setattr(collect.openweather, "fetch_uv_onecall", not_allowed)
    c = collect.collect_live(_settings())
    assert c.status["owm_uv"].startswith("skipped")
    assert c.status["openmeteo_uv"] == "ok"


def test_collect_live_source_failure_is_not_fatal(monkeypatch):
    _patch_live(monkeypatch, aqicn_fails=True)
    c = collect.collect_live(_settings())
    assert c.status["aqicn"].startswith("error")
    assert c.status["owm_weather"] == "ok"


def test_collect_live_without_keys_skips_sources(monkeypatch):
    _patch_live(monkeypatch)
    c = collect.collect_live(_settings(openweather_api_key="", aqicn_api_token=""))
    assert c.status["openweather"].startswith("skipped")
    assert c.status["aqicn"].startswith("skipped")
    assert c.status["openmeteo_uv"] == "ok"
    # Without any key, Open-Meteo still provides weather and air quality
    assert c.status["openmeteo_weather"] == "ok" and c.status["openmeteo_air"] == "ok"


def test_recent_open_meteo_requests_past_hours_in_utc(monkeypatch):
    from agentweather.ingestion import openmeteo

    calls = []
    payload = {"hourly": {"time": ["2026-03-10T11:00", "2026-03-10T12:00"], "pm2_5": [1, 2]}}
    monkeypatch.setattr(openmeteo, "get_json", lambda url, params: calls.append(params) or payload)
    df = openmeteo.fetch_recent_air_quality(31.5, 74.3)
    assert calls[0]["past_hours"] == openmeteo.RECENT_PAST_HOURS
    assert calls[0]["forecast_hours"] == 1 and calls[0]["timezone"] == "UTC"
    assert str(df["ts"].dt.tz) == "UTC" and list(df["pm2_5"]) == [1, 2]
    weather = openmeteo.fetch_recent_weather(31.5, 74.3)  # no weather vars in the payload
    assert calls[1]["wind_speed_unit"] == "ms"
    assert len(weather) == 2 and weather["temperature_c"].isna().all()


def test_collect_requires_location():
    with pytest.raises(ValueError, match="CITY_LAT"):
        collect.collect_live(Settings(_env_file=None))


def test_collect_history_priority_order(monkeypatch):
    monkeypatch.setattr(
        collect.openmeteo, "fetch_weather_history", lambda *a: _frame(temperature_c=1.0)
    )
    monkeypatch.setattr(
        collect.openweather, "fetch_air_pollution_history", lambda *a: _frame(pm2_5=10.0)
    )
    monkeypatch.setattr(
        collect.openmeteo, "fetch_air_quality_history", lambda *a: _frame(pm2_5=99.0, uv_index=2)
    )
    c = collect.collect_history(
        _settings(), date(2026, 1, 1), date(2026, 1, 2), now=pd.Timestamp("2026-02-01", tz="UTC")
    )
    assert list(c.status) == ["openmeteo_weather", "owm_air_history", "openmeteo_air"]
    # OpenWeather pollution history comes before Open-Meteo, so it wins in fusion
    assert c.frames[1]["pm2_5"].iloc[0] == 10.0


# ---------- regressions from the M1 review ----------

SECRET = "SUPERSECRET123"


def test_redact_masks_credential_params():
    text = f"/data/2.5/weather?lat=1&appid={SECRET}&units=metric /feed/?token={SECRET}"
    out = http.redact(text)
    assert SECRET not in out
    assert "appid=***" in out and "token=***" in out and "units=metric" in out


def test_network_error_does_not_leak_key(monkeypatch):
    """Regression (#1): requests puts the full URL (with appid=...) in its errors."""

    def boom(url, params, timeout):
        raise requests.ConnectionError(f"Max retries exceeded with url: /x?appid={params['appid']}")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(ApiError) as info:
        http.get_json("https://api.example/x", {"appid": SECRET})
    assert SECRET not in str(info.value)
    assert info.value.__cause__ is None  # original (unredacted) exception not chained


def test_http_error_body_does_not_leak_key(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Resp(401, f"bad token={SECRET}"))
    with pytest.raises(ApiError) as info:
        http.get_json("u", {})
    assert SECRET not in str(info.value)


def test_invalid_json_raises_api_error(monkeypatch):
    class _Bad(_Resp):
        def json(self):
            raise ValueError("no json")

    monkeypatch.setattr(requests, "get", lambda *a, **k: _Bad(200))
    with pytest.raises(ApiError, match="invalid JSON"):
        http.get_json("u", {})


def test_source_status_and_logs_are_redacted(monkeypatch, caplog):
    _patch_live(monkeypatch)

    def leaky(*a):
        raise RuntimeError(f"GET /feed/?token={SECRET} failed")

    monkeypatch.setattr(collect.aqicn, "fetch_feed", leaky)
    c = collect.collect_live(_settings())
    assert SECRET not in c.status["aqicn"]
    assert SECRET not in caplog.text


def test_secrets_hidden_in_settings_repr():
    s = _settings(openweather_api_key=SECRET)
    assert SECRET not in repr(s) and SECRET not in str(s)
    assert s.openweather_api_key.get_secret_value() == SECRET


def test_blank_env_values_count_as_unset(tmp_path, monkeypatch):
    """Regression (#7): `CITY_LAT=` in .env used to raise a ValidationError."""
    env = tmp_path / ".env"
    env.write_text("\n".join(["CITY_LAT=", "CITY_LON=", "OPENWEATHER_API_KEY="]), encoding="utf-8")
    for var in ("CITY_LAT", "CITY_LON", "OPENWEATHER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=env)
    assert s.city_lat is None and s.city_lon is None
    assert not s.openweather_api_key.get_secret_value()
    with pytest.raises(ValueError, match="CITY_LAT"):
        collect.collect_live(s)


def test_history_drops_rows_after_cutoff(monkeypatch):
    """Regression (#3): Open-Meteo returns provisional/future hours for recent days."""
    now = pd.Timestamp("2026-12-07 16:00", tz="UTC")
    hours = pd.date_range("2026-11-25", "2026-12-07 23:00", freq="h", tz="UTC")
    weather = pd.DataFrame({"ts": hours, "temperature_c": 1.0})
    monkeypatch.setattr(collect.openmeteo, "fetch_weather_history", lambda *a: weather)
    monkeypatch.setattr(collect.openmeteo, "fetch_air_quality_history", lambda *a: pd.DataFrame())
    c = collect.collect_history(
        _settings(openweather_api_key=""), date(2026, 11, 25), date(2026, 12, 7), now=now
    )
    kept = c.frames[0]["ts"]
    assert kept.max() == now - collect.HISTORY_SAFE_LAG
    assert (kept <= now).all()


def test_live_drops_future_rows(monkeypatch):
    _patch_live(monkeypatch)
    future = _frame(aqi_aqicn=55.0).assign(ts=pd.Timestamp("2030-01-01", tz="UTC"))
    monkeypatch.setattr(collect.aqicn, "fetch_feed", lambda *a: future)
    c = collect.collect_live(_settings())
    assert c.status["aqicn"] == "empty"
