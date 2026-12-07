import pandas as pd

from agentweather import cli
from agentweather.config import Settings
from agentweather.ingestion.collect import Collection


def _settings(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def test_describe_settings_masks_secrets():
    s = _settings(openweather_api_key="REALKEY123", city_name="Lahore", city_lat=31.5, city_lon=74)
    d = cli.describe_settings(s)
    assert d["openweather_api_key"] == "set"
    assert d["aqicn_api_token"] == "unset"
    assert d["city_name"] == "Lahore"
    assert "REALKEY123" not in str(d)


def test_status_category_drops_details():
    assert cli.status_category("error: HTTPError https://x/?appid=SECRET") == "error"
    assert cli.status_category("ok") == "ok"


def test_check_config_requires_location(capsys):
    assert cli.cmd_check_config(_settings(groq_api_key="G-SECRET")) == 1
    out = capsys.readouterr()
    assert "groq_api_key=set" in out.out
    assert "G-SECRET" not in out.out + out.err
    assert cli.cmd_check_config(_settings(city_lat=1.0, city_lon=2.0)) == 0


def test_collect_prints_summary_without_secrets(monkeypatch, capsys):
    c = Collection()
    c.status["owm_weather"] = "error: ApiError https://api/?appid=SECRET failed"
    c.status["openmeteo_uv"] = "ok"
    ts = pd.to_datetime(["2026-01-01"], utc=True)
    c.frames.append(pd.DataFrame({"ts": ts, "uv_index": [1.0]}))
    monkeypatch.setattr("agentweather.ingestion.collect.collect_live", lambda s: c)
    assert cli.cmd_collect(_settings(city_lat=1.0, city_lon=2.0)) == 0
    out = capsys.readouterr().out
    assert "source owm_weather: error" in out
    assert "SECRET" not in out
    assert "fused rows=1" in out


def test_collect_fails_when_no_source_returns_data(monkeypatch):
    monkeypatch.setattr("agentweather.ingestion.collect.collect_live", lambda s: Collection())
    assert cli.cmd_collect(_settings(city_lat=1.0, city_lon=2.0)) == 1
