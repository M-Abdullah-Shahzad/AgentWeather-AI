from agentweather.config import FORECAST_HORIZON_HOURS, TARGETS, Settings


def test_targets_cover_all_six_metrics():
    assert len(TARGETS) == 8  # precipitation and wind each have two outputs
    assert FORECAST_HORIZON_HOURS == 24


def test_settings_defaults(monkeypatch):
    monkeypatch.delenv("DATA_DRIFT_PSI_THRESHOLD", raising=False)
    s = Settings(_env_file=None)
    assert s.data_drift_psi_threshold == 0.2
    assert s.llm_fallback_model
