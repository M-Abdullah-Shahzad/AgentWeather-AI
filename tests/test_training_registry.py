import json
import re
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
    history_revised,
)


def _hopsworks(project):
    hosts = SimpleNamespace(SAAS_HOST="serverless.example.org")
    return SimpleNamespace(
        login=lambda **kwargs: project, constants=SimpleNamespace(HOSTS=hosts)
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
            # Hopsworks refuses any other character in a model name
            assert re.fullmatch(r"[a-zA-Z0-9_]+", kwargs["name"])
            self.calls += 1
            return model

    class Registry:
        python = PythonRegistry()

        def __init__(self, incumbent_score):
            self.incumbent_score = incumbent_score

        def get_models(self, name):
            assert name == "agentweather_aqi"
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
        _hopsworks(project),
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
        name = "agentweather_temperature_c"
        version = 2
        training_metrics = {"rmse": 1.2}

        def download(self, local_path):
            return str(model_dir)

    class ModelRegistry:
        def get_models(self, name):
            assert name == "agentweather_temperature_c"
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
        _hopsworks(project),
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


def test_champion_trained_on_revised_history_is_not_comparable(tmp_path):
    import pandas as pd

    from agentweather.training.artifacts import history_levels

    ts = pd.date_range("2024-01-01", "2026-03-01", freq="h", tz="UTC")
    features = pd.DataFrame({"ts": ts, "aqi": 150.0 + 60 * (ts.hour % 2)})
    levels = history_levels(features, "aqi")
    assert list(levels) == ["2024", "2025"]  # the unfinished year still changes

    longer = history_levels(features.iloc[:-24], "aqi")
    other_provider = history_levels(features.assign(aqi=features["aqi"] * 1.3), "aqi")
    assert not history_revised(levels, longer)
    assert history_revised(levels, other_provider)
    assert history_revised(None, levels)
    assert not history_revised(None, None)

    run = tmp_path / "run"
    (run / "aqi").mkdir(parents=True)
    (run / "aqi" / "model.joblib").write_bytes(b"model")
    registry = LocalModelRegistry(tmp_path / "models")
    for run_id, score, history, promoted in (
        ("first", 0.70, levels, True),
        ("same_history", 0.85, longer, False),
        ("revised_history", 0.85, other_provider, True),
        ("after", 0.86, other_provider, False),
    ):
        meta = {"run_id": run_id, "history_levels": history}
        decision = registry.promote("aqi", "ridge", "rmse_vs_persistence", score, run, meta)
        assert decision.promoted is promoted, run_id


def test_champion_from_another_sklearn_version_is_replaced(tmp_path):
    run = tmp_path / "run"
    (run / "aqi").mkdir(parents=True)
    (run / "aqi" / "model.joblib").write_bytes(b"model")
    registry = LocalModelRegistry(tmp_path / "models")
    for run_id, score, version, promoted in (
        ("first", 0.70, "1.9.0", True),
        ("patch_release", 0.85, "1.9.1", False),
        ("minor_release", 0.85, "1.10.0", True),
    ):
        meta = {"run_id": run_id, "libraries": {"scikit-learn": version}}
        decision = registry.promote("aqi", "ridge", "rmse_vs_persistence", score, run, meta)
        assert decision.promoted is promoted, run_id


def test_unreadable_champion_explains_what_to_do(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not a model")
    with pytest.raises(RuntimeError, match="another scikit-learn version"):
        inference._load_model(path, "aqi")


def test_score_of_a_champion_built_another_way_is_not_replaced_by_the_new_way():
    # This run's "sarimax" score belongs to a blended model; the champion has no blend
    old = Incumbent("sarimax", 0.80, NOW - timedelta(days=3), same_method=False)
    promoted, score, _ = decide(old, "ridge", 0.60, {"sarimax": 0.50, "ridge": 0.60}, NOW)
    assert promoted and score == 0.80


def test_the_same_model_trained_by_the_current_method_replaces_an_older_one():
    old = Incumbent("gbm", 0.385, NOW - timedelta(days=6), same_method=False)
    promoted, score, reason = decide(old, "gbm", 0.387, {"gbm": 0.387}, NOW)
    assert promoted and score == 0.385 and "current method" in reason
    # ...but not when it is clearly worse, nor when the champion was trained this way
    assert not decide(old, "gbm", 0.385 * 1.06, None, NOW)[0]
    same = Incumbent("gbm", 0.385, NOW - timedelta(days=6))
    assert not decide(same, "gbm", 0.387, None, NOW)[0]


def _registered(tmp_path, model):
    run = tmp_path / "run"
    (run / "aqi").mkdir(parents=True)
    joblib.dump(model, run / "aqi" / "model.joblib")
    registry = LocalModelRegistry(tmp_path / "models")
    registry.promote("aqi", "ridge", "rmse", 1.0, run, {"run_id": "run-1"})
    return str(registry.root)


def test_loader_rejects_unknown_unregistered_and_mismatched_champions(tmp_path):
    root = _registered(tmp_path, SimpleNamespace(target=SimpleNamespace(name="uv_index")))
    with pytest.raises(KeyError, match="unknown forecast target"):
        load_champion(root, "snow")
    with pytest.raises(KeyError, match="no champion registered"):
        load_champion(root, "uv_index")
    with pytest.raises(RuntimeError, match="target mismatch"):
        load_champion(root, "aqi")


def test_hopsworks_loader_reports_a_missing_model_or_file(tmp_path, monkeypatch):
    settings = Settings(_env_file=None, feature_store_backend="hopsworks")
    empty = tmp_path / "empty"
    empty.mkdir()
    registered = SimpleNamespace(download=lambda local_path: str(empty))
    monkeypatch.setattr(inference, "open_hopsworks_registry", lambda settings: None)
    with pytest.raises(KeyError, match="unknown forecast target"):
        load_registered_champion(settings, "snow", tmp_path)
    monkeypatch.setattr(inference, "hopsworks_champion", lambda registry, target: None)
    with pytest.raises(KeyError, match="no Hopsworks champion"):
        load_registered_champion(settings, "aqi", tmp_path)
    monkeypatch.setattr(inference, "hopsworks_champion", lambda registry, target: registered)
    with pytest.raises(FileNotFoundError, match="artifact missing"):
        load_registered_champion(settings, "aqi", tmp_path)
