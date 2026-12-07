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
    monkeypatch.setattr(collect.openweather, "fetch_uv_onecall", lambda *a: uv)
    monkeypatch.setattr(collect.openmeteo, "fetch_current_uv", lambda *a: 3.0)

    def aqicn_feed(*a):
        if aqicn_fails:
            raise ApiError("AQICN down")
        return _frame(aqi_aqicn=55.0)

    monkeypatch.setattr(collect.aqicn, "fetch_feed", aqicn_feed)


def test_collect_live_all_ok(monkeypatch):
    _patch_live(monkeypatch)
    c = collect.collect_live(_settings())
    assert c.status == {"owm_weather": "ok", "owm_air": "ok", "owm_uv": "ok", "aqicn": "ok"}
    assert len(c.frames) == 4
    assert set(c.raw["aqicn"]["source"]) == {"aqicn"}


def test_collect_live_uv_falls_back_to_openmeteo(monkeypatch):
    _patch_live(monkeypatch, uv=None)
    c = collect.collect_live(_settings())
    assert c.status["owm_uv"] == "empty"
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
    c = collect.collect_history(_settings(), date(2026, 1, 1), date(2026, 1, 2))
    assert list(c.status) == ["openmeteo_weather", "owm_air_history", "openmeteo_air"]
    # OpenWeather pollution history comes before Open-Meteo, so it wins in fusion
    assert c.frames[1]["pm2_5"].iloc[0] == 10.0
