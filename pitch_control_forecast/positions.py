"""The ball's and the teams' positions at a cutoff, for the graph stack's second stage, tactical features and graphs.
DFL's coordinates do not turn at half time, so every position along the pitch is turned to point towards the goal the
home team attacks: the home team stands, on average, between the ball and its own goal (goalkeeper included), so its
mean x over the half so far tells the side.

Acknowledgements: We used Claude Code to help write these features (team_shape, home_direction, ball_features,
lqr_team_shape), and we validated the results by running the code and by using tests."""

import numpy as np

from pitch_control_forecast import lqr
from pitch_control_forecast.fields import FRAMERATE

BALL_FEATURES = [
    "ball x",
    "ball y",
    "ball x speed",
    "ball y speed",
    "ball x change over 5 s",
    "home mean x",
    "away mean x",
    "home_possession",
    "away_possession",
]
TEAM_FEATURES = ["home mean x", "away mean x", "home spread", "away spread"]


def team_shape(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frames, 2) the mean position of a team's tracked players and (frames,) their mean distance from it, NaN
    without one. positions: (frames, players, 2)."""
    tracked = np.isfinite(positions[..., 0])
    count = tracked.sum(axis=1)
    centre = np.where(tracked[..., None], positions, 0.0).sum(axis=1) / np.maximum(count, 1)[:, None]
    centre[count == 0] = np.nan
    distance = np.linalg.norm(positions - centre[:, None], axis=-1)
    spread = np.where(tracked, distance, 0.0).sum(axis=1) / np.maximum(count, 1)
    spread[count == 0] = np.nan
    return centre, spread


def home_direction(tracking: dict) -> float:
    """+1 if the home team attacks towards +x, -1 towards -x (0 if unknown): the sign of the away team's mean x minus
    the home team's, averaged over a frame every second of the history."""
    cutoff = len(tracking["control"]) - 1
    frames = np.arange(cutoff % FRAMERATE, cutoff + 1, FRAMERATE)
    home_x, away_x = (team_shape(tracking[side][frames])[0][:, 0] for side in ("home", "away"))
    gap = away_x - home_x
    return float(np.sign(np.nanmean(gap))) if np.isfinite(gap).any() else 0.0


def ball_features(tracking: dict, direction: float) -> np.ndarray:
    """(BALL_FEATURES,) at the cutoff, the last frame of `tracking`: the ball's position, its velocity over the last
    second (m/s) and its change along the pitch over the last 5 s, the teams' mean x and possession; turned by
    `direction` (a half turn: x and y both change sign)."""
    cutoff = len(tracking["control"]) - 1
    ball = tracking["ball"]
    now = ball[cutoff] * direction
    second_before = ball[max(cutoff - FRAMERATE, 0)] * direction
    five_before = ball[cutoff - 5 * FRAMERATE, 0] * direction if cutoff >= 5 * FRAMERATE else np.nan
    home_x, away_x = (team_shape(tracking[side][cutoff : cutoff + 1])[0][0, 0] * direction for side in ("home", "away"))
    possession = tracking["possession"][cutoff]
    return np.array(
        [*now, *(now - second_before), now[0] - five_before, home_x, away_x, possession == 1, possession == 2],
        dtype=float,
    )


def lqr_team_shape(tracking: dict, weight: float, direction: float, seconds: int) -> np.ndarray:
    """(TEAM_FEATURES,) the teams' mean x (turned by `direction`) and spread `seconds` s after the cutoff, from the
    players' positions the LQR with `weight` forecasts, kept as lqr.ControlModel.predict keeps them."""
    target, state, now = lqr.player_state(tracking)
    forecast = lqr.steer(target, state, weight)[list(lqr.KNOTS_S).index(seconds)]
    forecast = np.where(np.isnan(forecast), now, forecast)
    forecast = np.where(np.isfinite(now[:, :1]), forecast, np.nan)
    home_players = tracking["home"].shape[1]
    (home_centre, home_spread), (away_centre, away_spread) = (
        team_shape(team[None]) for team in (forecast[:home_players], forecast[home_players:])
    )
    return np.array([home_centre[0, 0] * direction, away_centre[0, 0] * direction, home_spread[0], away_spread[0]])
