from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from agentweather.training.explainability import explain_tabular, save_explanation


def test_tree_explanation_has_feature_aligned_shap_values(tmp_path):
    pytest.importorskip("shap")
    rng = np.random.default_rng(42)
    background = rng.normal(size=(30, 2))
    estimator = RandomForestRegressor(n_estimators=5, random_state=42).fit(
        background, background[:, 0] * 2 + background[:, 1]
    )
    model = SimpleNamespace(
        estimators=[estimator],
        columns=["a", "b"],
        target=SimpleNamespace(name="temperature_c", kind="regression"),
        name="random_forest",
    )

    explanation = explain_tabular(
        model, background, np.array([[0.5, -0.5]]), max_background=20
    )
    assert explanation["feature_names"] == ["a", "b"]
    assert len(explanation["shap_values"][0]) == 2
    path = save_explanation(explanation, tmp_path / "temperature_c" / "explanation.json")
    assert path.is_file()
    assert path.read_text(encoding="utf-8").find('"target": "temperature_c"') >= 0


def test_explainability_rejects_unfitted_or_misaligned_inputs():
    model = SimpleNamespace(estimators=[], columns=["a"], target=None, name="fake")
    with pytest.raises(RuntimeError, match="fitted"):
        explain_tabular(model, np.ones((2, 1)), np.ones((1, 1)))
