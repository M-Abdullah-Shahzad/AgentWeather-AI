"""M3: labels, splits, leakage, metrics, models, selection and artifacts."""

import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from agentweather.pipelines import core
from agentweather.training import dataset as D
from agentweather.training import metrics as M
from agentweather.training.dataset import HOUR, MAX_HORIZON, Period
from agentweather.training.evaluate import FoldForecast, summarize
from agentweather.training.models.baselines import Climatology, Persistence, SeasonalPersistence
from agentweather.training.models.blend import HorizonBlend
from agentweather.training.models.tabular import TabularForecaster, gradient_boosting, ridge
from agentweather.training.pipeline import learn_blend
from agentweather.training.targets import BY_NAME, TARGETS
from tests.training_fakes import synthetic_features

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return synthetic_features(days=90)


@pytest.fixture(scope="module")
def frame(features) -> pd.DataFrame:
    return D.prepare(features)


def _periods(frame):
    return D.chronological_split(frame, val_days=15, test_days=15)


# --- labels ----------------------------------------------------------------------------


def test_horizon_24_labels_equal_the_weather_targets_labels(features, frame):
    targets = core.target_rows(core.build(_raw_from(features), *_span(features)), features.ts[0])
    targets = targets.set_index("ts")
    for target in TARGETS:
        labels = D.label_matrix(frame, target, 24)
        cols = [f"target_{c}" for c in _target_cols(target)]
        expected = targets.reindex(frame.index)[cols].to_numpy()
        both = ~np.isnan(expected).any(axis=1)
        np.testing.assert_allclose(labels[both], expected[both])


def _target_cols(target):
    return {
        "aqi": ["aqi"],
        "temperature_c": ["temperature_c"],
        "precip_mm": ["precip_mm"],
        "rain_probability": ["rain_probability"],
        "humidity_pct": ["humidity_pct"],
        "uv_index": ["uv_index"],
        "wind_speed_ms": ["wind_speed_ms"],
        "wind_dir_deg": ["wind_dir_sin", "wind_dir_cos"],
    }[target.name]


def _span(features):
    return features.ts.min(), features.ts.max()


def _raw_from(features):
    # rebuild raw rows from the observed columns (one source per hour)
    cols = [c for c in core.RAW_VALUE_COLS if c in features.columns]
    raw = features[["ts", *cols]].copy()
    raw.insert(0, "source", "owm_weather")
    return raw


def test_labels_are_missing_where_the_label_hour_was_imputed(frame):
    f = frame.copy()
    t = f.index[100]
    f.loc[t + 6 * HOUR, "imputed_flags"] = BY_NAME["aqi"].input_bits
    aqi = D.label_matrix(f, BY_NAME["aqi"], 6)
    temp = D.label_matrix(f, BY_NAME["temperature_c"], 6)
    assert np.isnan(aqi[100, 0]) and not np.isnan(temp[100, 0])
    assert not np.isnan(aqi[101, 0])


def test_hours_without_a_row_are_incomplete_and_have_no_labels(features):
    gappy = features.drop(index=range(500, 510))
    f = D.prepare(gappy)
    hole = pd.Timestamp(features.ts.iloc[505])
    assert not f.loc[hole, "window_complete"]
    pos = f.index.get_loc(hole)
    assert np.isnan(D.label_matrix(f, BY_NAME["temperature_c"], 3)[pos - 3, 0])
    assert hole not in D.Period("all", f.index.min(), f.index.max()).origins(f)


# --- splits and leakage -------------------------------------------------------------------


def test_split_is_chronological_with_embargo(frame):
    train, val, test = _periods(frame)
    assert train.end < val.start and val.end < test.start
    for period in (train, val, test):
        origins = period.origins(frame)
        assert len(origins) > 0
        assert origins.min() + HOUR >= period.start
        assert origins.max() + MAX_HORIZON * HOUR <= period.end  # every label inside
    assert train.origins(frame).max() + MAX_HORIZON * HOUR < val.start


def test_incomplete_windows_are_never_origins(frame):
    f = frame.copy()
    bad = f.index[400]
    f.loc[bad, "window_complete"] = False
    f.loc[f.index[401], D.FEATURES[0]] = np.nan
    origins = Period("all", f.index.min(), f.index.max()).origins(f)
    assert bad not in origins and f.index[401] not in origins


def test_walk_forward_folds_tile_the_test_period(frame):
    _, _, test = _periods(frame)
    folds = D.walk_forward_folds(test, 3)
    assert folds[0].start == test.start and folds[-1].end == test.end
    for a, b in zip(folds, folds[1:], strict=False):
        assert b.start == a.end + HOUR


def test_stacked_rows_only_use_the_past(frame):
    origins = frame.index[200:260]
    before = D.stack(frame, origins, BY_NAME["temperature_c"])
    future = frame.copy()
    future.loc[future.index > origins.max(), D.FEATURES] = 999.0
    after = D.stack(future, origins, None)
    np.testing.assert_array_equal(before.X, after.X)
    # "same hour yesterday" is the value at t + h - 24
    row = 5
    h = int(before.horizons[row])
    col = before.columns.index("temperature_c_same_hour_yesterday")
    t = before.origins[row]
    assert before.X[row, col] == frame.loc[t + (h - 24) * HOUR, "temperature_c"]


def _leakage_models():
    models = [
        Persistence(),
        SeasonalPersistence(),
        Climatology(),
        TabularForecaster("ridge", ridge(1.0), {}),
        TabularForecaster("gradient_boosting", gradient_boosting(max_iter=30), {}),
    ]
    from agentweather.training.models import lstm, sarimax

    if sarimax.available()[0]:
        models.append(sarimax.SarimaxForecaster(fit_days=14, context_days=7))
    if lstm.available():
        models.append(lstm.LstmForecaster(epochs=1, hidden=4))
    return models


@pytest.mark.parametrize("model", _leakage_models(), ids=lambda m: m.name)
def test_no_model_sees_the_future(frame, model):
    target = BY_NAME["temperature_c"]
    train, val, _ = _periods(frame)
    model.fit(frame, target, train)
    origins = val.origins(frame, step_h=12)
    pred = model.predict(frame, origins)
    future = frame.copy()
    cols = list(dict.fromkeys(["temperature_c", "wind_dir_sin", *D.FEATURES]))
    future.loc[future.index > origins.max(), cols] += 25.0
    np.testing.assert_allclose(model.predict(future, origins), pred)


@pytest.mark.parametrize(
    "model",
    [Climatology(), TabularForecaster("ridge", ridge(1.0), {})],
    ids=lambda m: m.name,
)
def test_fitting_uses_no_labels_outside_the_training_period(frame, model):
    target = BY_NAME["temperature_c"]
    train, val, _ = _periods(frame)
    a = copy.deepcopy(model).fit(frame, target, train)
    changed = frame.copy()
    changed.loc[changed.index > train.end, "temperature_c"] += 30.0
    b = copy.deepcopy(model).fit(changed, target, train)
    origins = val.origins(frame, step_h=12)
    np.testing.assert_allclose(a.predict(frame, origins), b.predict(frame, origins))


# --- metrics ------------------------------------------------------------------------------


def test_metrics_match_hand_computed_values():
    y, p = np.array([1.0, 2.0, 3.0, np.nan]), np.array([2.0, 2.0, 5.0, 1.0])
    assert M.mae(y, p) == pytest.approx(1.0)
    assert M.rmse(y, p) == pytest.approx(np.sqrt(5 / 3))
    assert M.r2(y, p) == pytest.approx(1 - 5 / 2)
    assert M.mape(np.array([0.5, 2.0]), np.array([5.0, 3.0])) == pytest.approx(50.0)  # 0.5 < floor
    assert M.brier(np.array([1.0, 0.0]), np.array([0.8, 0.4])) == pytest.approx((0.04 + 0.16) / 2)
    assert M.roc_auc(np.array([1.0, 0.0, 1.0, 0.0]), np.array([0.9, 0.1, 0.8, 0.2])) == 1.0
    assert np.isnan(M.roc_auc(np.array([0.0, 0.0]), np.array([0.1, 0.2])))


def test_angular_error_wraps_around_north():
    def vec(deg):
        r = np.deg2rad(np.atleast_1d(deg))
        return np.column_stack([np.sin(r), np.cos(r)])

    assert M.angular_mae(vec(350), vec(10)) == pytest.approx(20.0)
    assert M.angular_mae(vec([90, 0]), vec([270, 0])) == pytest.approx(90.0)


def test_score_picks_meaningful_metrics_per_target():
    y = np.ones((4, 24, 1))
    assert "mape" in M.score(BY_NAME["aqi"], y, y)
    assert "mape" not in M.score(BY_NAME["temperature_c"], y, y)  # crosses zero
    assert set(M.score(BY_NAME["rain_probability"], y, y)) >= {"brier", "roc_auc", "accuracy"}
    assert M.primary(BY_NAME["wind_dir_deg"]) == "angular_mae"


# --- models -------------------------------------------------------------------------------


def test_baselines_are_what_they_claim(frame):
    target = BY_NAME["temperature_c"]
    train, val, _ = _periods(frame)
    origins = val.origins(frame, step_h=24)[:3]
    p = Persistence().fit(frame, target, train).predict(frame, origins)
    s = SeasonalPersistence().fit(frame, target, train).predict(frame, origins)
    for i, t in enumerate(origins):
        assert (p[i, :, 0] == frame.loc[t, "temperature_c"]).all()
        for h in (1, 12, 24):
            assert s[i, h - 1, 0] == frame.loc[t + (h - 24) * HOUR, "temperature_c"]


def test_models_beat_persistence_on_a_daily_cycle(frame):
    # The synthetic series is a daily cycle: persistence is poor at 12 h, the
    # seasonal baseline and the learned models are not.
    target = BY_NAME["temperature_c"]
    train, val, _ = _periods(frame)
    origins = val.origins(frame, step_h=6)
    labels = D.label_grid(frame, origins, target)

    def err(model):
        return M.rmse(labels, model.fit(frame, target, train).predict(frame, origins))

    base = err(Persistence())
    assert err(SeasonalPersistence()) < base
    assert err(TabularForecaster("gb", gradient_boosting(max_iter=100), {})) < base * 0.5


def test_predictions_stay_in_physical_range(frame):
    train, val, _ = _periods(frame)
    origins = val.origins(frame, step_h=12)
    for name, (lo, hi) in {
        "rain_probability": (0, 1),
        "humidity_pct": (0, 100),
        "precip_mm": (0, np.inf),
        "wind_dir_deg": (-1, 1),
    }.items():
        target = BY_NAME[name]
        model = TabularForecaster("ridge", ridge(1.0), {}).fit(frame, target, train)
        pred = model.predict(frame, origins)
        assert pred.shape == (len(origins), MAX_HORIZON, target.outputs)
        assert (pred >= lo).all() and (pred <= hi).all()


def test_training_is_reproducible(frame):
    target = BY_NAME["aqi"]
    train, val, _ = _periods(frame)
    origins = val.origins(frame, step_h=12)
    a = TabularForecaster("gb", gradient_boosting(max_iter=40), {}).fit(frame, target, train)
    b = TabularForecaster("gb", gradient_boosting(max_iter=40), {}).fit(frame, target, train)
    np.testing.assert_array_equal(a.predict(frame, origins), b.predict(frame, origins))


def test_lstm_is_reproducible_and_shaped():
    from agentweather.training.models import lstm

    if not lstm.available():
        pytest.skip("torch not installed")
    f = D.prepare(synthetic_features(days=40))
    train, val, _ = D.chronological_split(f, val_days=5, test_days=5)
    origins = val.origins(f, step_h=12)
    target = BY_NAME["rain_probability"]
    a = lstm.LstmForecaster(epochs=1, hidden=4).fit(f, target, train).predict(f, origins)
    b = lstm.LstmForecaster(epochs=1, hidden=4).fit(f, target, train).predict(f, origins)
    np.testing.assert_allclose(a, b)
    assert a.shape == (len(origins), 24, 1) and ((a >= 0) & (a <= 1)).all()


def test_sarimax_is_not_used_for_unsuitable_targets(frame):
    from agentweather.training.models import sarimax

    if not sarimax.available()[0]:
        pytest.skip("statsmodels unavailable")
    train, _, _ = _periods(frame)
    for name in ("precip_mm", "rain_probability", "wind_dir_deg"):
        with pytest.raises(sarimax.NotApplicable):
            sarimax.SarimaxForecaster().fit(frame, BY_NAME[name], train)


# --- selection, pipeline and artifacts --------------------------------------------------


def test_baseline_is_selected_when_nothing_beats_it(frame, monkeypatch):
    from agentweather.training import pipeline

    class Terrible(Persistence):
        name = "terrible"
        family = "machine_learning"

        def _predict(self, frame, origins):
            return super()._predict(frame, origins) + 50.0

    monkeypatch.setattr(
        pipeline,
        "_candidates",
        lambda target, config, notes: {
            "persistence": [Persistence()],
            "seasonal_persistence": [SeasonalPersistence()],
            "terrible": [Terrible()],
        },
    )
    _, val, test = _periods(frame)
    config = pipeline.TrainConfig(fast=True, folds=1, eval_step_h=12)
    res = pipeline.train_target(frame, BY_NAME["temperature_c"], [val], test, config)
    assert res.selected == "seasonal_persistence"
    assert any("no model beat" in n for n in res.notes)
    assert set(res.test) == {"persistence", "seasonal_persistence", "terrible"}
    assert not res.production_ready and "a baseline" in res.readiness_reasons[0]


def test_pipeline_end_to_end_and_artifacts(features, tmp_path):
    from agentweather.feature_store.schemas import SCHEMA_FINGERPRINTS
    from agentweather.training.artifacts import save_run
    from agentweather.training.pipeline import TrainConfig, run_training

    config = TrainConfig(
        test_days=15,
        val_folds=2,
        val_fold_days=10,
        val_spacing_days=20,
        folds=2,
        eval_step_h=12,
        fast=True,
        sarimax=False,
        lstm=False,
        targets=("temperature_c", "rain_probability", "wind_dir_deg"),
    )
    result = run_training(features, config)
    for name, tr in result.results.items():
        assert tr.selected in tr.validation
        # every family was scored on validation and walk-forward test
        assert set(tr.test) == set(tr.validation)
        assert "persistence" in tr.test
        assert tr.selected == min(tr.validation_relative, key=tr.validation_relative.get), name
        assert tr.validation_relative["persistence"] == pytest.approx(1.0)
        assert all(len(v) == 2 for v in tr.validation_folds.values())
        assert all(len(v) == 2 for v in tr.test_folds.values())

    out = save_run(result, features, tmp_path)
    rep = json.loads((out / "report.json").read_text())
    assert set(rep["targets"]) == set(config.targets)
    assert "h=24" in (out / "report.md").read_text()
    meta = json.loads((out / "temperature_c" / "metadata.json").read_text())
    contract = meta["feature_contract"]
    assert contract["weather_features_fingerprint"] == SCHEMA_FINGERPRINTS[("weather_features", 1)]
    assert meta["data_hash"] == rep["data_hash"] and len(meta["data_hash"]) == 16
    assert meta["test"]["overall"]["n"] > 0
    assert isinstance(meta["production_ready"], bool)
    assert meta["production_ready"] == (meta["readiness_reasons"] == [])
    assert set(rep["targets"]["temperature_c"]["test_folds"]["persistence"][0]) >= {"rmse"}

    model = joblib.load(out / "temperature_c" / "model.joblib")
    frame = D.prepare(features)
    origins = frame.index[-30:-25]
    expected = result.results["temperature_c"].model.predict(frame, origins)
    np.testing.assert_allclose(model.predict(frame, origins), expected)


def test_validation_folds_span_the_year_before_the_test_period():
    idx = pd.date_range("2024-01-01", "2026-01-01", freq="h", tz="UTC")
    frame = pd.DataFrame(index=idx)
    test_start = pd.Timestamp("2025-11-01", tz="UTC")
    folds = D.validation_folds(frame, test_start, folds=4, fold_days=21, spacing_days=91)
    assert [f.name for f in folds] == ["val1", "val2", "val3", "val4"]
    assert folds[-1].end == test_start - HOUR  # the last fold ends at the test period
    assert {f.start.month for f in folds} == {1, 4, 7, 10}  # 91-day spacing: every season
    for a, b in zip(folds, folds[1:], strict=False):
        assert b.start - a.start == pd.Timedelta(91, unit="D")
    # folds without 30 days of history before them are dropped
    short = D.validation_folds(frame, idx[0] + pd.Timedelta(80, unit="D"), 4, 21, 30)
    assert all(f.start - idx[0] >= pd.Timedelta(30, unit="D") for f in short)
    with pytest.raises(ValueError):
        D.validation_folds(frame, idx[0] + pd.Timedelta(40, unit="D"), 2, 21, 30)


def test_relative_score_weighs_every_season_equally():
    from agentweather.training.evaluate import Evaluation
    from agentweather.training.pipeline import relative

    def ev(v):
        return Evaluation("x", {"rmse": v})

    # 10 % better in a high-error season, 50 % worse in a low-error one: worse overall
    assert relative([ev(90.0), ev(15.0)], [ev(100.0), ev(10.0)], "rmse") == pytest.approx(1.2)

    # Rain amount: a dry season with almost no error must not outweigh a wet one
    wet_and_dry = [ev(1.0), ev(0.03)], [ev(2.0), ev(0.01)]
    assert relative(*wet_and_dry, "rmse") > 1
    assert relative(*wet_and_dry, "rmse", pooled=True) == pytest.approx(1.03 / 2.01)
    assert [t.name for t in TARGETS if t.mostly_zero] == ["precip_mm"]


def test_readiness_gate():
    from agentweather.training.evaluate import Evaluation
    from agentweather.training.pipeline import readiness

    def tests(**v):
        return {k: Evaluation(k, {"rmse": x}) for k, x in v.items()}

    val = {"persistence": 1.0, "seasonal_persistence": 0.8, "ridge": 0.7}
    ok, why = readiness("ridge", val, tests(persistence=5, climatology=4, ridge=3), "rmse")
    assert ok and why == []
    # loses to climatology on test (the AQI / precipitation failure mode)
    ok, why = readiness("ridge", val, tests(persistence=5, climatology=2.9, ridge=3), "rmse")
    assert not ok and "best baseline on the test period" in why[0]
    # wins validation narrowly against persistence but not seasonal persistence
    val2 = {"persistence": 1.0, "seasonal_persistence": 0.6, "ridge": 0.7}
    ok, why = readiness("ridge", val2, tests(persistence=5, ridge=3), "rmse")
    assert not ok and "seasonal_persistence on validation" in why[0]


def test_too_little_history_is_refused(features):
    with pytest.raises(ValueError, match="not enough history"):
        D.chronological_split(D.prepare(features.tail(24 * 40)), val_days=10, test_days=10)


# --- blend with the current value -----------------------------------------------------


def _fold(name, seed, model_error, now_error_per_hour):
    rng = np.random.default_rng(seed)
    labels = rng.normal(20, 5, size=(60, 24, 1))
    noise = rng.normal(size=(2, 60, 24, 1))
    steps = np.arange(1, 25)[None, :, None]
    model = FoldForecast(name, labels + noise[0] * model_error, labels)
    now = FoldForecast(name, labels + noise[1] * now_error_per_hour * steps, labels)
    return model, now


def test_blend_trusts_the_current_value_early_and_the_model_later():
    folds = [_fold(f"f{i}", i, 3.0, 0.5) for i in range(4)]
    model, now = [m for m, _ in folds], [n for _, n in folds]
    shares, blended = learn_blend(BY_NAME["temperature_c"], model, now)
    assert shares[0] >= 0.8 and shares[-1] <= 0.2
    target = BY_NAME["temperature_c"]
    plain, mixed = summarize("m", target, model)[0], summarize("m", target, blended)[0]
    assert mixed.by_horizon[1]["rmse"] < 0.5 * plain.by_horizon[1]["rmse"]
    assert mixed.overall["rmse"] < plain.overall["rmse"]
    assert mixed.by_horizon[24]["rmse"] < 1.1 * plain.by_horizon[24]["rmse"]


def test_blend_is_off_when_the_current_value_does_not_help():
    folds = [_fold(f"f{i}", i, 0.1, 5.0) for i in range(4)]
    shares, blended = learn_blend(
        BY_NAME["temperature_c"], [m for m, _ in folds], [n for _, n in folds]
    )
    assert not shares.any()
    np.testing.assert_allclose(blended[0].pred, folds[0][0].pred)


def test_a_fold_is_scored_with_a_blend_learned_on_the_other_folds():
    folds = [_fold(f"f{i}", i, 3.0, 0.5) for i in range(3)]
    odd = _fold("odd", 9, 0.1, 9.0)  # here the current value is useless
    model, now = [m for m, _ in [*folds, odd]], [n for _, n in [*folds, odd]]
    _, blended = learn_blend(BY_NAME["temperature_c"], model, now)
    # Its own labels would have switched the blend off; the score must show the damage
    assert np.abs(blended[-1].pred - model[-1].pred).max() > 1
    one_fold = learn_blend(BY_NAME["temperature_c"], model[:1], now[:1])
    assert not one_fold[0].any() and one_fold[1][0] is model[0]


def test_each_hour_ahead_gets_its_own_share_of_the_current_value():
    # The current value is good for the next hour and again a day later (daily cycle),
    # poor in between: no single decaying share can follow that
    rng = np.random.default_rng(0)
    hours = np.arange(1, 25)
    now_error = np.where((hours <= 2) | (hours >= 23), 0.3, 6.0)[None, :, None]
    model, now = [], []
    for i in range(4):
        labels = rng.normal(20, 5, size=(80, 24, 1))
        noise = rng.normal(size=(2, 80, 24, 1))
        model.append(FoldForecast(f"f{i}", labels + 2.0 * noise[0], labels))
        now.append(FoldForecast(f"f{i}", labels + now_error * noise[1], labels))
    shares, _ = learn_blend(BY_NAME["temperature_c"], model, now)
    assert shares[0] >= 0.8 and shares[-1] >= 0.8
    assert shares[11] <= 0.3


def test_blended_model_uses_the_value_at_the_origin(frame):
    target = BY_NAME["temperature_c"]
    periods = _periods(frame)
    train = periods[0]
    origins = periods[-1].origins(frame, 24)[:3]
    all_now = HorizonBlend(Climatology(), np.ones(24)).fit(frame, target, train)
    np.testing.assert_allclose(
        all_now.predict(frame, origins), Persistence().fit(frame, target, train).predict(
            frame, origins
        )
    )
    off = HorizonBlend(Climatology(), np.zeros(24)).fit(frame, target, train)
    np.testing.assert_allclose(
        off.predict(frame, origins), Climatology().fit(frame, target, train).predict(
            frame, origins
        )
    )
    assert all_now.params()["now_shares"] == [1.0] * 24 and all_now.name == "climatology"


def test_a_blend_saved_with_one_decaying_share_still_forecasts(frame):
    # Champions saved before per-hour shares (artifacts.METHOD 2) hold weight and decay
    target = BY_NAME["temperature_c"]
    periods = _periods(frame)
    origins = periods[-1].origins(frame, 24)[:3]
    fitted = HorizonBlend(Climatology(), np.zeros(24)).fit(frame, target, periods[0])
    old = HorizonBlend.__new__(HorizonBlend)
    old.__dict__ = {k: v for k, v in fitted.__dict__.items() if k != "shares"}
    old.weight, old.decay_h = 0.6, 4.0
    expected = 0.6 * np.exp(-np.arange(24) / 4.0)
    np.testing.assert_allclose(old.now_shares(), expected)
    np.testing.assert_allclose(
        old.predict(frame, origins),
        HorizonBlend(Climatology(), expected).fit(frame, target, periods[0]).predict(
            frame, origins
        ),
    )


def test_explanation_of_a_blend_states_the_share_of_the_current_value(features, frame):
    from agentweather.training.explainability import explain_latest_forecast
    from agentweather.training.models.tabular import TabularForecaster, ridge

    model = HorizonBlend(TabularForecaster("ridge", ridge(1.0), {}), np.linspace(0.9, 0.3, 24))
    model.fit(frame, BY_NAME["temperature_c"], _periods(frame)[0])
    result = explain_latest_forecast(model, features, max_background=20)
    assert result["model"] == "ridge"
    assert result["now_share"] == pytest.approx(0.3)
