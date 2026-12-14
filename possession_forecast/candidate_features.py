"""Candidate features for the possession forecast that are compared in pipelines.possession but not used by
forecast_model.py (the event features, which it uses, are in forecast_model.py). Computed from the kit's input up to the
cutoff and seen from the side in possession there ('own'), as in forecast_model.compute_features.

- Kinematics: velocities and accelerations of kinematics.kinematics (double Savitzky-Golay), taken at the cutoff from
  the last KINEMATICS_FRAMES positions only (pitch_control_forecast.fields.END_WEIGHTS), so with no look-ahead.
"""

import numpy as np

from pitch_control_forecast.fields import END_WEIGHTS, KINEMATICS_FRAMES
from possession_forecast.forecast_model import attack_sign_home

KINEMATIC_FEATURES = [
    "k_car_speed",
    "k_car_acc",
    "k_car_acc_fwd",
    "k_opp_closing",
    "k_opp_acc_toward",
    "k_ball_speed",
    "k_ball_acc",
    "k_d_diff_1",
]


def kinematic_features(home: np.ndarray, away: np.ndarray, ball: np.ndarray, current: int) -> np.ndarray:
    """KINEMATIC_FEATURES at the last frame of `home`, `away` (frames, players, 2) and `ball` (frames, 2), the side
    `current` (1 home, 2 away) in possession. NaN where fewer than KINEMATICS_FRAMES frames are given; a player
    missing in any of them has no kinematics and is left out."""
    features = dict.fromkeys(KINEMATIC_FEATURES, np.nan)
    if len(ball) < KINEMATICS_FRAMES or np.isnan(ball[-KINEMATICS_FRAMES:]).any():
        return np.array(list(features.values()))
    own, opponents = (home, away) if current == 1 else (away, home)
    attack = attack_sign_home(home[-1], away[-1]) * (1 if current == 1 else -1)
    own_now, own_velocity, own_acceleration = smoothed_kinematics(own)
    opp_now, opp_velocity, opp_acceleration = smoothed_kinematics(opponents)
    ball_now, ball_velocity, ball_acceleration = smoothed_kinematics(ball[:, None])
    if len(own_now) == 0 or len(opp_now) == 0:
        return np.array(list(features.values()))
    ball_now, ball_velocity, ball_acceleration = ball_now[0], ball_velocity[0], ball_acceleration[0]
    carrier = int(np.argmin(np.hypot(*(own_now - ball_now).T)))
    to_carrier = own_now[carrier] - opp_now
    marker = int(np.argmin(np.hypot(*to_carrier.T)))
    towards = to_carrier[marker] / max(np.hypot(*to_carrier[marker]), 0.1)  # unit vector, marker -> carrier
    ball_in_1s = ball_now + ball_velocity
    own_in_1s = np.hypot(*(own_now + own_velocity - ball_in_1s).T).min()
    opp_in_1s = np.hypot(*(opp_now + opp_velocity - ball_in_1s).T).min()
    features |= {
        "k_car_speed": np.hypot(*own_velocity[carrier]),
        "k_car_acc": np.hypot(*own_acceleration[carrier]),
        "k_car_acc_fwd": own_acceleration[carrier, 0] * attack,
        "k_opp_closing": (opp_velocity[marker] - own_velocity[carrier]) @ towards,
        "k_opp_acc_toward": opp_acceleration[marker] @ towards,
        "k_ball_speed": np.hypot(*ball_velocity),
        "k_ball_acc": np.hypot(*ball_acceleration),
        "k_d_diff_1": np.clip(opp_in_1s - own_in_1s, -30, 30),
    }
    return np.array(list(features.values()), dtype=float)


def smoothed_kinematics(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smoothed position, velocity (m/s) and acceleration (m/s²), each (players, 2), at the last of `positions`
    (frames, players, 2), for the players tracked in all of the last KINEMATICS_FRAMES frames."""
    window = positions[-KINEMATICS_FRAMES:]
    tracked = ~np.isnan(window).any(axis=(0, 2))
    window = np.moveaxis(window[:, tracked], 0, -1)  # (players, 2, frames)
    return tuple(window @ END_WEIGHTS[name] for name in ("position", "velocity", "acceleration"))
