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


def test_backfill_needs_a_range_or_fill_gaps(capsys):
    import pytest

    with pytest.raises(SystemExit):
        cli.main(["backfill", "--start", "2026-01-01"])
    assert "--start and --end, or --fill-gaps" in capsys.readouterr().err


def _memory_store(monkeypatch):
    from agentweather.feature_store.store import MemoryStore

    store = MemoryStore()
    monkeypatch.setattr(cli, "_store", lambda s: store)
    return store


def test_ingest_exit_code_reflects_no_data(monkeypatch, capsys):
    from agentweather.pipelines import hourly
    from agentweather.pipelines.hourly import RunReport

    _memory_store(monkeypatch)
    ts = pd.Timestamp("2026-01-01", tz="UTC")
    for status, code in [("ok", 0), ("partial", 0), ("no_data", 1)]:
        report = RunReport(run_id="r", run_hour=ts, mode="hourly", status=status)
        monkeypatch.setattr(hourly, "run_hourly", lambda s, store, r=report: r)
        assert cli.cmd_ingest(_settings(city_lat=1.0, city_lon=2.0)) == code
    assert "status=no_data" in capsys.readouterr().out


def test_backfill_fill_gaps_with_nothing_to_fill(monkeypatch, capsys):
    from agentweather.pipelines import backfill

    _memory_store(monkeypatch)
    monkeypatch.setattr(backfill, "fill_gaps_range", lambda store, days: None)
    args = cli.build_parser().parse_args(["backfill", "--fill-gaps", "--days", "10"])
    assert cli.cmd_backfill(_settings(), args) == 0
    assert "no gaps in the last 10 days" in capsys.readouterr().out


def test_check_gaps_lists_missing_hours(monkeypatch, capsys):
    from agentweather.feature_store.schemas import RAW_OBSERVATIONS
    from agentweather.pipelines import core
    from tests.pipeline_fakes import collection

    store = _memory_store(monkeypatch)
    now = pd.Timestamp.now(tz="UTC").floor("h")
    hrs = pd.date_range(now - pd.Timedelta(47, unit="h"), now, freq="h")
    raw, _ = core.raw_rows(collection(hrs, skip=hrs[10:13]), "seed", now)
    store.insert(RAW_OBSERVATIONS, raw)
    assert cli.cmd_check_gaps(_settings(), days=2) == 0
    out = capsys.readouterr().out
    assert "(3 h)" in out and "readable raw hours 45 of 49" in out


def test_missing_hopsworks_settings_give_a_clean_error(monkeypatch, capsys):
    monkeypatch.setenv("HOPSWORKS_API_KEY", "")
    monkeypatch.setenv("HOPSWORKS_PROJECT", "")
    monkeypatch.chdir("tests")  # no .env here
    assert cli.main(["check-hopsworks"]) == 2
    assert "HOPSWORKS_API_KEY and HOPSWORKS_PROJECT must be set" in capsys.readouterr().err
