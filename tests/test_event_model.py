"""Checks of the shot model's feature adapter (shot_prediction/event_model.py) on a synthetic half."""

import numpy as np
from scipy.signal import savgol_coeffs

from shot_prediction.event_model import (
    FRAMERATE,
    SG_DEGREE,
    SG_WINDOW,
    SLOPE_WEIGHTS,
    EventModel,
    cutoff_kinematics,
    goalkeeper,
    home_attacks_right,
    shot_features,
)

RUN_SPEED = 1.0  # m/s of the synthetic players along +x; slow, so that all stay on the pitch for 8 s


def synthetic_half(frames: int) -> dict:
    """A first half in the spec's format: ten home players in the left half and ten away players in the right half,
    all running along +x at RUN_SPEED, each team's goalkeeper deepest, the home team in possession of the ball in play
    next to its first outfield player."""
    seconds = np.arange(frames) / FRAMERATE
    start_x = np.array([-42.0, *np.linspace(-35, -5, 9)])
    lanes_y = np.linspace(-30, 30, 10)
    home = np.zeros((frames, 10, 2))
    home[..., 0] = start_x + RUN_SPEED * seconds[:, None]
    home[..., 1] = lanes_y
    away = home * [-1, 1]  # mirrored, so the away goalkeeper is deepest on the right
    away[..., 0] += 2 * RUN_SPEED * seconds[:, None]  # running along +x too
    ball = home[:, 1] + [1.0, 0.0]
    return {
        "home": home,
        "away": away,
        "ball": ball,
        "possession": np.ones(frames, dtype=np.int8),
        "active": np.ones(frames, dtype=bool),
        "time": seconds,
        "frame": 10000 + np.arange(frames),
        "cutoff_time": float(seconds[-1]),
    }


def test_slope_weights_are_scipys_savitzky_golay_derivative():
    expected = savgol_coeffs(SG_WINDOW, SG_DEGREE, deriv=1, delta=1 / FRAMERATE, pos=SG_WINDOW - 1, use="dot")
    assert np.allclose(SLOPE_WEIGHTS, expected, atol=1e-12)


def test_cutoff_kinematics_give_the_running_velocity_and_reject_a_jump():
    half = synthetic_half(50)
    kinematics = cutoff_kinematics(half["home"], half["frame"])
    assert np.allclose(kinematics[:, 2:], [RUN_SPEED, 0.0])
    half["home"][-5, 3] += 5.0  # a 5 m jump of one player within the last SG_WINDOW frames
    jumped = cutoff_kinematics(half["home"], half["frame"])
    assert np.isnan(jumped[3]).all() and np.isfinite(np.delete(jumped, 3, axis=0)).all()


def test_direction_and_goalkeepers_follow_the_teams_halves():
    half = synthetic_half(50)
    assert home_attacks_right(half["home"], half["away"]) is True
    assert goalkeeper(half["home"], defends_left=True) == 0
    assert goalkeeper(half["away"], defends_left=False) == 0


def test_predict_returns_two_integer_decisions_from_one_frame_on():
    model = EventModel("shot_prediction")
    for frames in (1, 20, 200):
        decisions = model.predict(synthetic_half(frames))
        assert decisions.shape == (2,) and decisions.dtype.kind == "i" and np.isin(decisions, [0, 1, 2]).all()
    features = shot_features(synthetic_half(200))
    assert np.isfinite([features["own_pitch_share_t"], features["progress_last_5s_m"]]).all()
