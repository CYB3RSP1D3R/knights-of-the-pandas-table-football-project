"""The tactical features: hand-made features of where the players and the ball are at a cutoff, turned so that the
home team attacks towards +x (positions.home_direction): the teams' last lines, lengths and widths, who is near the
ball and goal-side of it, how close the players mark, and how the home control changes if players own the cells by
their k nearest or move on at their velocity. Numpy only.

Acknowledgements: We used Claude Code to help write these features (cell_centres, ownership, team_features,
features_at_cutoff), and we validated the results by running the code and checking numerical results."""

import numpy as np

from pitch_control_forecast.fields import END_WEIGHTS, kinematics_at
from pitch_control_forecast.positions import home_direction

NEIGHBOURS = (3, 5)  # ownership by the k nearest players (k = 1 is the Voronoi control)
AHEAD_S = (1, 2)  # Voronoi control of the players moved on at their velocity
NEAR_BALL_M = 10.0
FEATURES = [
    "home last line x",
    "away last line x",
    "home length",
    "away length",
    "home width",
    "away width",
    "home nearest to ball (m)",
    "away nearest to ball (m)",
    "home within 10 m of ball",
    "away within 10 m of ball",
    "home goal-side of ball",
    "away goal-side of ball",
    "home marking distance (m)",
    "away marking distance (m)",
    *[f"{k} nearest ownership - Voronoi" for k in NEIGHBOURS],
    *[f"Voronoi {seconds} s on at velocity - now" for seconds in AHEAD_S],
]


def cell_centres(bounds: np.ndarray) -> np.ndarray:
    """(cells, 2) the centres of 1 m cells tiling the pitch of `bounds` [x_min, x_max, y_min, y_max]."""
    x_min, x_max, y_min, y_max = bounds
    xs = x_min + 0.5 + np.arange(int(np.ceil(x_max - x_min)))
    ys = y_min + 0.5 + np.arange(int(np.ceil(y_max - y_min)))
    return np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2).astype(np.float32)


def ownership(positions: np.ndarray, home: np.ndarray, cells: np.ndarray, neighbours: int) -> float:
    """The home share of the cells, each owned by its `neighbours` nearest tracked players in proportion to how many
    of them are home players. positions: (players, 2), home: (players,) bool."""
    tracked = np.isfinite(positions[:, 0])
    distance = np.linalg.norm(cells[:, None] - positions[tracked][None].astype(np.float32), axis=-1)
    if neighbours > 1:
        nearest = np.argpartition(distance, neighbours - 1, axis=1)[:, :neighbours]
    else:
        nearest = distance.argmin(1)[:, None]
    return float(home[tracked][nearest].mean())


def team_features(
    now: np.ndarray, velocity: np.ndarray, home: np.ndarray, ball: np.ndarray, direction: float, cells: np.ndarray
) -> np.ndarray:
    """(FEATURES,) at one cutoff. now, velocity: (players, 2) as tracked (not turned); home: (players,) bool; ball:
    (2,); direction: +1 if the home team attacks towards +x, -1 otherwise."""
    turned, ball_turned = now * direction, ball * direction
    tracked = np.isfinite(turned[:, 0])
    sides = {"home": turned[home & tracked], "away": turned[~home & tracked]}
    home_x, away_x = np.sort(sides["home"][:, 0]), np.sort(sides["away"][:, 0])
    values = [home_x[1], away_x[-2]]  # the deepest outfield player of each team (its goalkeeper is the deepest)
    values += [home_x[-1] - home_x[1], away_x[-2] - away_x[0]]
    for name, x in (("home", home_x[0]), ("away", away_x[-1])):
        outfield = sides[name][sides[name][:, 0] != x]
        values.append(np.ptp(outfield[:, 1]))
    distances = {name: np.linalg.norm(team - ball_turned, axis=1) for name, team in sides.items()}
    values += [distances["home"].min(), distances["away"].min()]
    values += [(distances["home"] < NEAR_BALL_M).sum(), (distances["away"] < NEAR_BALL_M).sum()]
    values += [(sides["home"][:, 0] < ball_turned[0]).sum(), (sides["away"][:, 0] > ball_turned[0]).sum()]
    home_outfield = sides["home"][sides["home"][:, 0] != home_x[0]]
    away_outfield = sides["away"][sides["away"][:, 0] != away_x[-1]]
    values.append(np.linalg.norm(away_outfield[:, None] - sides["home"][None], axis=-1).min(1).mean())  # home marks
    values.append(np.linalg.norm(home_outfield[:, None] - sides["away"][None], axis=-1).min(1).mean())  # away marks
    voronoi = ownership(now, home, cells, 1)
    values += [ownership(now, home, cells, k) - voronoi for k in NEIGHBOURS]
    moving = np.where(np.isfinite(velocity), velocity, 0.0)
    values += [ownership(now + moving * seconds, home, cells, 1) - voronoi for seconds in AHEAD_S]
    return np.array(values, dtype=float)


def features_at_cutoff(tracking: dict) -> np.ndarray:
    """(FEATURES,) at the last frame of `tracking`; NaN if the ball is not tracked or a team has fewer than two
    tracked players."""
    cutoff = len(tracking["control"]) - 1
    positions = np.concatenate([tracking["home"], tracking["away"]], axis=1)
    home = np.arange(positions.shape[1]) < tracking["home"].shape[1]
    now, ball = positions[cutoff], tracking["ball"][cutoff]
    tracked = np.isfinite(now[:, 0])
    if not np.isfinite(ball).all() or (home & tracked).sum() < 2 or (~home & tracked).sum() < 2:
        return np.full(len(FEATURES), np.nan)
    velocity = kinematics_at(positions, [cutoff], END_WEIGHTS["velocity"])[0]
    cells = cell_centres(tracking["pitch_bounds"])
    return team_features(now, velocity, home, ball, home_direction(tracking), cells)
