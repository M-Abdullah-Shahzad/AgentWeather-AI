import json
import sys
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import joblib
import pytest

from agentweather.config import Settings
from agentweather.training import inference
from agentweather.training.inference import load_champion, load_registered_champion
from agentweather.training.registry import (
    HopsworksModelRegistry,
    Incumbent,
    LocalModelRegistry,
    decide,
)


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

        def get_models(self, name):
            assert name == "agentweather-aqi"
            versions = [(1, 0.1), (2, self.incumbent_score)]  # version 2 is the champion
            return [
                SimpleNamespace(
                    version=version,
                    training_metrics={"rmse": score},
                    description='{"model": "ridge"}',
                )
                for version, score in versions
            ]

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


def test_local_champion_loader_reads_promoted_version(tmp_path):
    run = tmp_path / "run"
    (run / "temperature_c").mkdir(parents=True)
    joblib.dump({"model": "ridge"}, run / "temperature_c" / "model.joblib")
    root = tmp_path / "models"
    LocalModelRegistry(root).promote(
        "temperature_c",
        "ridge",
        "rmse",
        1.0,
        run,
        {"run_id": "run-1", "feature_contract": {"version": 1}},
    )

    model, entry = load_champion(str(root), "temperature_c")
    assert model == {"model": "ridge"}
    assert entry["version"] == "run-1"
    with pytest.raises(KeyError, match="unknown forecast target"):
        load_champion(str(root), "../outside")


def test_hopsworks_champion_loader_downloads_model_artifact(tmp_path, monkeypatch):
    model_dir = tmp_path / "downloaded"
    model_dir.mkdir()
    joblib.dump({"model": "hopsworks"}, model_dir / "model.joblib")
    (model_dir / "metadata.json").write_text(
        json.dumps({"model": "ridge", "run_id": "run-2"}), encoding="utf-8"
    )

    class Registered:
        name = "agentweather-temperature_c"
        version = 2
        training_metrics = {"rmse": 1.2}

        def download(self, local_path):
            return str(model_dir)

    class ModelRegistry:
        def get_models(self, name):
            assert name == "agentweather-temperature_c"
            older = SimpleNamespace(version=1, training_metrics={"rmse": 0.1})
            return [older, Registered()]

    project = type(
        "Project",
        (),
        {"get_model_registry": lambda self: ModelRegistry()},
    )()
    monkeypatch.setitem(
        sys.modules,
        "hopsworks",
        type("Hopsworks", (), {"login": staticmethod(lambda **kwargs: project)})(),
    )
    settings = Settings(
        _env_file=None,
        feature_store_backend="hopsworks",
        hopsworks_api_key="secret",
        hopsworks_project="weather",
    )

    model, entry = load_registered_champion(settings, "temperature_c", tmp_path)
    assert model == {"model": "hopsworks"}
    assert entry["version"] == 2 and entry["model"] == "ridge"


NOW = datetime(2026, 12, 1, tzinfo=UTC)


def test_champion_from_an_easy_period_is_rescored_on_the_candidate_folds():
    lucky = Incumbent("sarimax", 0.40, NOW - timedelta(days=3))
    assert decide(lucky, "ridge", 0.55, None, NOW)[0] is False
    promoted, score, _ = decide(lucky, "ridge", 0.55, {"sarimax": 0.70, "ridge": 0.55}, NOW)
    assert promoted and score == 0.70
    assert decide(lucky, "ridge", 0.55, {"sarimax": 0.50, "ridge": 0.55}, NOW)[0] is False


def test_same_model_is_refreshed_only_when_better_or_old():
    recent = Incumbent("ridge", 0.50, NOW - timedelta(days=3))
    old = Incumbent("ridge", 0.50, NOW - timedelta(days=31))
    assert decide(recent, "ridge", 0.52, {"ridge": 0.52}, NOW)[0] is False
    assert decide(recent, "ridge", 0.49, {"ridge": 0.49}, NOW)[0] is True
    assert decide(old, "ridge", 0.52, {"ridge": 0.52}, NOW)[0] is True


def test_champion_saved_with_a_raw_score_is_compared_on_the_relative_one(tmp_path):
    run = tmp_path / "run"
    (run / "aqi").mkdir(parents=True)
    (run / "aqi" / "model.joblib").write_bytes(b"model")
    registry = LocalModelRegistry(tmp_path / "models")
    registry.promote(
        "aqi", "ridge", "rmse", 41.3, run,
        {"run_id": "legacy", "validation_relative_to_persistence": 0.71},
    )
    metric = "rmse_vs_persistence"
    assert not registry.promote("aqi", "ridge", metric, 0.80, run, {"run_id": "b"}).promoted
    assert registry.promote("aqi", "ridge", metric, 0.70, run, {"run_id": "c"}).promoted


def test_model_needing_a_missing_package_says_what_to_install(monkeypatch, tmp_path):
    def load(path):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    monkeypatch.setattr(inference.joblib, "load", load)
    with pytest.raises(RuntimeError, match="requirements-training.txt"):
        inference._load_model(tmp_path / "model.joblib", "aqi")
