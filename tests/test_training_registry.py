from agentweather.training.registry import LocalModelRegistry


def test_registry_gate_promotes_better_and_rejects_worse(tmp_path):
    run = tmp_path / "20260101T000000Z"
    for target in ("temperature_c",):
        (run / target).mkdir(parents=True)
        (run / target / "model.joblib").write_bytes(b"model")
    registry = LocalModelRegistry(tmp_path / "models")

    first = registry.promote(
        "temperature_c", "ridge", "rmse", 1.2, run, {"run_id": "first"}
    )
    worse = registry.promote(
        "temperature_c", "ridge", "rmse", 1.5, run, {"run_id": "second"}
    )
    assert first.promoted
    assert not worse.promoted
    assert registry.current("temperature_c")["run_id"] == "first"
    assert (registry.root / "champions" / "temperature_c" / "model.joblib").exists()


def test_registry_gate_accepts_improvement(tmp_path):
    run = tmp_path / "20260102T000000Z"
    (run / "aqi").mkdir(parents=True)
    (run / "aqi" / "model.joblib").write_bytes(b"model")
    registry = LocalModelRegistry(tmp_path / "models")
    registry.promote("aqi", "ridge", "rmse", 30.0, run, {"run_id": "first"})
    better = registry.promote("aqi", "sarimax", "rmse", 28.0, run, {"run_id": "second"})
    assert better.promoted
    assert registry.current("aqi")["run_id"] == "second"
