"""Checks of the control models (pitch_control_forecast) and their scoring (pipelines.forecast), on synthetic halves."""

import subprocess
import sys

import numpy as np
import pytest
from floodlight import XY
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kinematics.kinematics import kinematics
from pipelines.forecast import band_errors, uninterrupted_cutoffs
from pitch_control_forecast import lqr, ridge, trees
from pitch_control_forecast.fields import (
    control_features,
    training_rows,
    END_WEIGHTS,
    FORECAST_FRAMES,
    FRAMERATE,
    every_frame,
    history,
    home_control,
    kinematics_at,
)

PITCH_BOUNDS = np.array([-52.5, 52.5, -34.0, 34.0])
WAVE_S = 80  # period of the synthetic control


def synthetic_half(seconds: int) -> dict:
    """A half in the spec's format: one home player at x = -20 m and one away player at x = 20 m standing still, the
    ball always in play and the home team in possession, and a home control that swings around 0.5 every WAVE_S."""
    frames = seconds * FRAMERATE
    home, away = np.zeros((frames, 1, 2)), np.zeros((frames, 1, 2))
    home[..., 0], away[..., 0] = -20.0, 20.0
    control = 0.5 + 0.2 * np.sin(2 * np.pi * np.arange(frames) / (WAVE_S * FRAMERATE))
    return {
        "home": home,
        "away": away,
        "possession": np.ones(frames, dtype=np.int8),
        "active": np.ones(frames, dtype=bool),
        "control": np.column_stack([control, 1 - control]),
        "framerate": FRAMERATE,
        "pitch_bounds": PITCH_BOUNDS,
    }


@pytest.fixture(scope="module")
def fitted_trees() -> trees.ControlModel:
    return trees.ControlModel().fit([synthetic_half(600) for _ in range(3)])


@pytest.fixture(scope="module")
def fitted_ridge() -> ridge.ControlModel:
    return ridge.ControlModel().fit([synthetic_half(600) for _ in range(3)])


def test_every_frame_draws_straight_lines_through_the_knots():
    forecast = every_frame(0.5, np.array([1, 2]), np.array([0.6, 1.4]))
    assert forecast.shape == (FORECAST_FRAMES, 2)
    assert forecast[FRAMERATE - 1, 0] == pytest.approx(0.6)  # row 24 is 1 s after the cutoff
    assert forecast[FRAMERATE // 2 - 1, 0] == pytest.approx(0.5 + 0.1 * 12 / FRAMERATE)
    assert forecast[-1, 0] == 1.0  # beyond the last knot the last value is kept, within [0, 1]
    assert np.allclose(forecast.sum(axis=1), 1)


def test_kinematics_at_the_cutoff_equals_kinematics_of_the_history_up_to_it():
    positions = np.cumsum(np.random.default_rng(0).normal(0, 0.05, (300, 3, 2)), axis=0)
    cutoff = 200
    velocity, acceleration = kinematics(XY(positions[: cutoff + 1].reshape(cutoff + 1, -1), framerate=FRAMERATE))
    assert np.allclose(kinematics_at(positions, [cutoff], END_WEIGHTS["velocity"])[0], velocity[-1])
    assert np.allclose(kinematics_at(positions, [cutoff], END_WEIGHTS["acceleration"])[0], acceleration[-1])
    assert np.isnan(kinematics_at(positions, [10], END_WEIGHTS["velocity"])).all()  # too little history


def test_home_control_splits_the_pitch_at_the_halfway_line_between_two_players():
    home, away = np.array([[[-20.0, 0.0]]]), np.array([[[20.0, 0.0]]])
    assert home_control(home, away, PITCH_BOUNDS)[0] == pytest.approx(0.5, abs=0.01)


def test_lqr_brings_a_player_back_to_the_usual_position():
    state = np.array([[[10.0, 0.0], [0.0, 0.0]]])  # 10 m from the usual position along x, standing still
    path = lqr.steer(np.zeros((1, 2)), state, 1e-2)[:, 0, 0]
    assert np.all(np.diff(path[:10]) < 0)  # straight back in the first 10 s
    assert path.min() > -0.5 and abs(path[-1]) < 0.01  # a small overshoot, settled by 40 s


def test_lqr_keeps_the_control_of_players_standing_on_their_usual_positions():
    fields = synthetic_half(400)
    now = home_control(fields["home"][-1:], fields["away"][-1:], PITCH_BOUNDS)[0]
    fields["control"][:] = [now, 1 - now]
    forecast = lqr.ControlModel().predict(fields)
    assert forecast.shape == (FORECAST_FRAMES, 2)
    assert np.allclose(forecast[:, 0], now)


def test_trees_features_at_a_cutoff_equal_the_training_rows():
    fields = synthetic_half(300)
    seconds = np.array([70, 151, 299])
    training = trees.origin_features(fields, np.arange(0, 300 * FRAMERATE, FRAMERATE), seconds)
    for second, row in zip(seconds, training):
        past = history(fields, second * FRAMERATE)
        assert np.allclose(trees.origin_features(past, np.arange(0, second * FRAMERATE + 1, FRAMERATE), [second]), row)


def test_trees_forecast_the_swing_better_than_holding_the_control(fitted_trees):
    fields = synthetic_half(600)
    trees_errors, hold_errors = [], []
    for cutoff in np.arange(100, 500, 7) * FRAMERATE:
        actual = fields["control"][cutoff + 1 : cutoff + 1 + FORECAST_FRAMES]
        forecast = fitted_trees.predict(history(fields, cutoff))
        assert np.allclose(forecast.sum(axis=1), 1) and ((0 <= forecast) & (forecast <= 1)).all()
        trees_errors.append(np.abs(forecast - actual).mean())
        hold_errors.append(np.abs(fields["control"][cutoff] - actual).mean())
    assert np.mean(trees_errors) < np.mean(hold_errors) / 2


def test_ridge_forecasts_the_swing_better_than_holding_the_control(fitted_ridge):
    fields = synthetic_half(600)
    ridge_errors, hold_errors = [], []
    for cutoff in np.arange(100, 500, 7) * FRAMERATE:
        actual = fields["control"][cutoff + 1 : cutoff + 1 + FORECAST_FRAMES]
        forecast = fitted_ridge.predict(history(fields, cutoff))
        assert np.allclose(forecast.sum(axis=1), 1) and ((0 <= forecast) & (forecast <= 1)).all()
        ridge_errors.append(np.abs(forecast - actual).mean())
        hold_errors.append(np.abs(fields["control"][cutoff] - actual).mean())
    assert np.mean(ridge_errors) < np.mean(hold_errors)


def test_ridge_equals_scikit_learns_imputer_scaler_and_ridge():
    halves = [synthetic_half(600) for _ in range(3)]
    halves[0]["possession"][: 300 * FRAMERATE] = 2  # so that no feature is constant
    model = ridge.ControlModel().fit(halves)
    features, targets = training_rows(halves, ridge.KNOTS_S, ridge.TRAIN_EVERY_S, control_features)
    reference = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=ridge.PENALTY)).fit(features, targets)
    assert np.allclose(model.design(features) @ model.coefficients, reference.predict(features))


def test_band_errors_average_home_and_away_in_percentage_points():
    actual = np.full((FORECAST_FRAMES, 2), 0.5)
    forecast = actual + np.column_stack([np.full(FORECAST_FRAMES, 0.1), np.full(FORECAST_FRAMES, -0.1)])
    forecast[750:] = 0.5
    assert band_errors(forecast, actual) == pytest.approx({"0-10 s": 10, "10-20 s": 10, "20-30 s": 10, "30-40 s": 0})


def test_uninterrupted_cutoffs_have_40_s_of_play_before_and_after():
    fields = synthetic_half(300)
    fields["active"][100 * FRAMERATE : 110 * FRAMERATE] = False  # a 10 s stoppage
    cutoffs = uninterrupted_cutoffs(fields, 5)
    assert len(cutoffs) and (cutoffs % (5 * FRAMERATE) == 0).all()
    for cutoff in cutoffs:
        assert fields["active"][cutoff - FORECAST_FRAMES + 1 : cutoff + FORECAST_FRAMES + 1].all()
    assert not np.any((cutoffs >= 60 * FRAMERATE) & (cutoffs < 150 * FRAMERATE))


def test_saved_models_predict_as_before(fitted_trees, fitted_ridge, tmp_path):
    fields = history(synthetic_half(400), 300 * FRAMERATE)
    fitted_lqr = lqr.ControlModel()
    fitted_lqr.weight = 1e-3
    for model in (fitted_lqr, fitted_trees, fitted_ridge):
        model.save(tmp_path)
        assert np.array_equal(type(model)(tmp_path).predict(fields), model.predict(fields))
    assert lqr.ControlModel(tmp_path).weight == 1e-3


def test_the_models_import_no_training_code():
    models = "pitch_control_forecast.lqr, pitch_control_forecast.ridge, pitch_control_forecast.trees"
    imports = f"import sys, {models}; print(*sys.modules)"
    loaded = {
        name.split(".")[0] for name in subprocess.check_output([sys.executable, "-c", imports], text=True).split()
    }
    assert loaded.isdisjoint({"pipelines", "data_loading", "preprocessing", "analysis"})
