"""Graphs of the players and the ball at a cutoff, for the graph models: one node per tracked player and one for the
ball, turned so that the home team attacks towards +x, plus the control features the ridge uses (graph-level)."""

import warnings

import numpy as np
import pandas as pd

from pitch_control_forecast import lqr
from pitch_control_forecast.fields import (
    CONTROL_FEATURES,
    END_WEIGHTS,
    FRAMERATE,
    control_features,
    kinematics_at,
)

POSITION_KNOTS_S = np.arange(1, 11)  # option A forecasts the players' positions 1-10 s after the cutoff
CONTROL_KNOTS_S = np.arange(1, 41)  # option B forecasts the change of the home control 1-40 s after it
LQR_WEIGHT = 1e-4
HALF_LENGTH_M, HALF_WIDTH_M = 52.5, 34.0
NODE_FEATURES = [
    "x",
    "y",
    "vx",
    "vy",
    "offset from usual x",
    "offset from usual y",
    "has usual position",
    "change of x over 3 s",
    "change of y over 3 s",
    *[f"LQR {axis} change at {depth} s" for depth in (2, 5, 10) for axis in "xy"],
    "home",
    "away",
    "ball",
    "team has the ball",
]
GRAPH_FEATURES = ["current control - 0.5", *CONTROL_FEATURES]
X_COLUMNS = [0, 2, 4, 7, 9, 11, 13]  # the node features along x and along y, which the symmetries turn
Y_COLUMNS = [1, 3, 5, 8, 10, 12, 14]
HOME_COLUMN, AWAY_COLUMN = 15, 16


def directions(fields: dict, cutoffs: np.ndarray) -> np.ndarray:
    """(cutoffs,) +1 where the home team attacks towards +x, -1 otherwise, from the teams' mean x every second up to
    each cutoff (whole seconds), as positions.home_direction."""
    seconds = np.arange(0, len(fields["control"]), FRAMERATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a second without a tracked player gives NaN
        home_x, away_x = (np.nanmean(fields[side][seconds, :, 0], axis=1) for side in ("home", "away"))
    gap = pd.Series(away_x - home_x).expanding().mean().to_numpy()
    return np.sign(gap[cutoffs // FRAMERATE])


def usual_positions(positions: np.ndarray, cutoffs: np.ndarray) -> np.ndarray:
    """(cutoffs, players, 2) each player's mean position over the seconds of the half up to each cutoff, NaN with
    fewer than lqr.MIN_HISTORY_S of them, as lqr.team_state."""
    samples = positions[::FRAMERATE]
    tracked = np.isfinite(samples[..., :1])
    totals = np.cumsum(np.where(tracked, samples, 0.0), axis=0)
    counts = np.cumsum(tracked, axis=0)
    seconds = cutoffs // FRAMERATE
    usual = totals[seconds] / np.maximum(counts[seconds], 1)
    return np.where(counts[seconds] >= lqr.MIN_HISTORY_S, usual, np.nan)


def half_graphs(fields: dict, cutoffs: np.ndarray) -> dict:
    """The graphs at `cutoffs` (frames, whole seconds) of one half: node features (cutoffs, nodes, NODE_FEATURES), the
    node mask, graph features, option A's and B's targets, and what turns a forecast back into Voronoi control."""
    assert (cutoffs % FRAMERATE == 0).all()
    direction = directions(fields, cutoffs)[:, None, None]
    home_players = fields["home"].shape[1]
    positions = np.concatenate([fields["home"], fields["away"]], axis=1)
    now = positions[cutoffs]
    smoothed = kinematics_at(positions, cutoffs, END_WEIGHTS["position"])
    velocity = kinematics_at(positions, cutoffs, END_WEIGHTS["velocity"])
    fresh = np.isnan(smoothed[..., 0])  # tracked too briefly for kinematics: the LQR leaves them where they are
    smoothed = np.where(np.isfinite(smoothed), smoothed, now)
    velocity = np.nan_to_num(velocity)
    usual = usual_positions(positions, cutoffs)
    target = np.where(np.isfinite(usual), usual, smoothed)
    state = np.stack([smoothed - target, velocity], axis=-1)  # (cutoffs, players, axes, offset/velocity)
    steered = target + np.stack([state @ step.T for step in lqr.transitions(LQR_WEIGHT)])[..., 0]
    lqr_change = steered[POSITION_KNOTS_S - 1] - smoothed  # (knots, cutoffs, players, 2)
    lqr_change = np.nan_to_num(np.moveaxis(lqr_change, 0, 2)) * direction[..., None]
    lqr_change[fresh] = 0.0
    three_before = positions[np.maximum(cutoffs - 3 * FRAMERATE, 0)]

    turned = smoothed * direction
    players = np.concatenate(
        [
            turned / [HALF_LENGTH_M, HALF_WIDTH_M],
            velocity * direction / 5,
            np.nan_to_num((smoothed - usual) * direction) / 20,
            np.isfinite(usual[..., :1]).astype(float),
            np.nan_to_num((now - three_before) * direction) / 10,
            lqr_change[:, :, [1, 4, 9]].reshape(*now.shape[:2], 6) / 10,
            np.zeros((*now.shape[:2], 4)),
        ],
        axis=-1,
    )
    players[:, :home_players, -4] = 1.0
    players[:, home_players:, -3] = 1.0
    possession = fields["possession"][cutoffs]
    players[:, :home_players, -1] = possession[:, None] == 1
    players[:, home_players:, -1] = possession[:, None] == 2

    ball = fields["ball"][cutoffs]
    ball_turned = ball * direction[:, 0]
    ball_node = np.zeros((len(cutoffs), 1, len(NODE_FEATURES)))
    ball_node[:, 0, :2] = ball_turned / [HALF_LENGTH_M, HALF_WIDTH_M]
    ball_node[:, 0, 2:4] = (ball - fields["ball"][np.maximum(cutoffs - FRAMERATE, 0)]) * direction[:, 0] / 5
    ball_node[:, 0, 7:9] = (ball - fields["ball"][np.maximum(cutoffs - 3 * FRAMERATE, 0)]) * direction[:, 0] / 10
    ball_node[:, 0, -2] = 1.0

    nodes = np.nan_to_num(np.concatenate([players, ball_node], axis=1))
    mask = np.concatenate([np.isfinite(now[..., 0]), np.isfinite(ball[:, :1])], axis=1)

    control = pd.Series(fields["control"][:, 0]).ffill().fillna(0.5).to_numpy()
    current = control[cutoffs]
    seconds = np.arange(0, len(fields["control"]), FRAMERATE)
    graph = np.column_stack([current - 0.5, control_features(fields, seconds, cutoffs // FRAMERATE)])

    later = cutoffs[:, None] + POSITION_KNOTS_S * FRAMERATE
    inside = later < len(positions)
    future = np.full((*later.shape, positions.shape[1], 2), np.nan)
    future[inside] = positions[later[inside]]
    position_targets = (np.moveaxis(future, 1, 2) - smoothed[:, :, None]) * direction[..., None]

    later = cutoffs[:, None] + CONTROL_KNOTS_S * FRAMERATE
    control_targets = np.full(later.shape, np.nan)
    control_targets[later < len(control)] = fields["control"][later[later < len(control)], 0]
    control_targets -= current[:, None]

    return {
        "nodes": nodes.astype(np.float32),
        "mask": mask,
        "graph": np.nan_to_num(graph).astype(np.float32),
        "position_targets": position_targets.astype(np.float32),  # (cutoffs, players, knots, 2), turned
        "control_targets": control_targets.astype(np.float32),
        "lqr_change": lqr_change.astype(np.float32),  # (cutoffs, players, knots, 2), turned
        "direction": direction[:, 0, 0],
        "start": smoothed,  # raw (not turned) positions the forecast changes start from
        "now": now,
        "current": current,
        "home_players": home_players,
    }
