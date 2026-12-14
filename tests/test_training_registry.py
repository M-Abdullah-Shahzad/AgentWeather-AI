import sys

import pytest

from agentweather.config import Settings
from agentweather.training.registry import HopsworksModelRegistry, LocalModelRegistry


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
    assert (
        registry.root / "versions" / "temperature_c" / "first" / "model.joblib"
    ).exists()
    decisions = (registry.root / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(decisions) == 2
    assert '"promoted": false' in decisions[1]


def test_registry_gate_accepts_improvement(tmp_path):
    run = tmp_path / "20260102T000000Z"
    (run / "aqi").mkdir(parents=True)
    (run / "aqi" / "model.joblib").write_bytes(b"model")
    registry = LocalModelRegistry(tmp_path / "models")
    registry.promote("aqi", "ridge", "rmse", 30.0, run, {"run_id": "first"})
    better = registry.promote("aqi", "sarimax", "rmse", 28.0, run, {"run_id": "second"})
    assert better.promoted
    assert registry.current("aqi")["run_id"] == "second"


def test_registry_rejects_nonfinite_score_and_unsafe_target(tmp_path):
    registry = LocalModelRegistry(tmp_path / "models")


    with pytest.raises(ValueError, match="finite"):
        registry.promote("aqi", "ridge", "rmse", float("nan"), tmp_path, {})
    with pytest.raises(ValueError, match="invalid model target"):
        registry.promote("../aqi", "ridge", "rmse", 1.0, tmp_path, {})


def test_hopsworks_registry_only_creates_a_better_model(tmp_path, monkeypatch):
    class Model:
        version = 3

        def __init__(self):
            self.saved = False

        def save(self, path):
            self.saved = True

    model = Model()

    class PythonRegistry:
        calls = 0

        def create_model(self, **kwargs):
            self.calls += 1
            return model

    class Registry:
        python = PythonRegistry()

        def __init__(self, incumbent_score):
            self.incumbent_score = incumbent_score

        def get_best_model(self, **kwargs):
            if self.incumbent_score is None:
                return None
            return type(
                "Incumbent",
                (),
                {"training_metrics": {"rmse": self.incumbent_score}, "version": 1},
            )()

    mr = Registry(1.0)
    project = type("Project", (), {"get_model_registry": lambda self: mr})()
    monkeypatch.setitem(
        sys.modules,
        "hopsworks",
        type("Hopsworks", (), {"login": staticmethod(lambda **kwargs: project)})(),
    )
    run = tmp_path / "run"
    (run / "aqi").mkdir(parents=True)

    adapter = HopsworksModelRegistry(
        Settings(hopsworks_api_key="secret", hopsworks_project="project")
    )
    ignored = adapter.promote("aqi", "ridge", "rmse", 1.2, run, {"run_id": "worse"})
    assert ignored["promoted"] is False
    assert mr.python.calls == 0

    mr.incumbent_score = 1.5
    promoted = adapter.promote("aqi", "ridge", "rmse", 1.2, run, {"run_id": "better"})
    assert promoted["promoted"] is True
    assert mr.python.calls == 1
    assert model.saved
