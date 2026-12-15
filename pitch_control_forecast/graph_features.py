"""The graph of a cutoff for the graph networks (graph_network.py): one node per tracked player and one for the ball,
turned so that the home team attacks towards +x, and the control features as graph features. Built from the history
alone, so training and forecasting see the same thing. Numpy only.

Acknowledgements: We used Claude Code to help write the graph (usual_positions, cutoff_graph, tracked_only, padded,
batched), and we validated the results by running the model and by running on the data data."""

import numpy as np

from pitch_control_forecast import lqr, ridge
from pitch_control_forecast.fields import END_WEIGHTS, FRAMERATE, current_control, kinematics_at
from pitch_control_forecast.positions import home_direction

POSITION_KNOTS_S = np.arange(1, 11)  # graph positions forecasts the players' positions 1-10 s after the cutoff
CONTROL_KNOTS_S = np.arange(1, 41)  # graph control forecasts the change of the home control 1-40 s after it
LQR_WEIGHT = 1e-4  # graph positions corrects this LQR's changes of position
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
X_COLUMNS = [0, 2, 4, 7, 9, 11, 13]  # the node features along x and along y, which the symmetries turn
Y_COLUMNS = [1, 3, 5, 8, 10, 12, 14]
HOME_COLUMN, AWAY_COLUMN, BALL_COLUMN = 15, 16, 17
GRAPH_SIGNS = 5  # the first five graph features change sign when home and away swap; the last two swap places
LQR_SHOWN = [int(np.flatnonzero(POSITION_KNOTS_S == depth)[0]) for depth in (2, 5, 10)]


def usual_positions(positions: np.ndarray) -> np.ndarray:
    """(players, 2) each player's mean position once a second up to the last frame, NaN with fewer than
    lqr.MIN_HISTORY_S such seconds (as lqr.team_state)."""
    cutoff = len(positions) - 1
    samples = positions[cutoff % FRAMERATE :: FRAMERATE]
    tracked = np.isfinite(samples[..., :1])
    seconds = tracked.sum(axis=0)
    usual = np.where(tracked, samples, 0.0).sum(axis=0) / np.maximum(seconds, 1)
    return np.where(seconds >= lqr.MIN_HISTORY_S, usual, np.nan)


def cutoff_graph(tracking: dict) -> dict:
    """The graph at the last frame of `tracking`, its nodes in the order home players, away players, ball:
    nodes (nodes, NODE_FEATURES), mask (nodes,) True where tracked, graph (GRAPH features: the current control - 0.5
    and ridge's CONTROL_FEATURES), lqr_change (nodes, POSITION_KNOTS_S, 2) the LQR's change of position (turned, 0 at
    the ball), start (players, 2) where the players' changes start from (not turned), direction and home_players."""
    cutoff = len(tracking["control"]) - 1
    direction = home_direction(tracking) or 1.0
    home_players = tracking["home"].shape[1]
    positions = np.concatenate([tracking["home"], tracking["away"]], axis=1)
    now = positions[cutoff]
    smoothed = kinematics_at(positions, [cutoff], END_WEIGHTS["position"])[0]
    velocity = np.nan_to_num(kinematics_at(positions, [cutoff], END_WEIGHTS["velocity"])[0])
    fresh = np.isnan(smoothed[:, 0])  # tracked too briefly for kinematics: the LQR leaves them where they are
    smoothed = np.where(np.isfinite(smoothed), smoothed, now)
    usual = usual_positions(positions)
    target = np.where(np.isfinite(usual), usual, smoothed)
    state = np.stack([smoothed - target, velocity], axis=-1)  # (players, axes, offset/velocity)
    steered = target + np.stack([state @ step.T for step in lqr.transitions(LQR_WEIGHT)])[..., 0]
    lqr_change = np.nan_to_num(np.moveaxis(steered[POSITION_KNOTS_S - 1] - smoothed, 0, 1)) * direction
    lqr_change[fresh] = 0.0
    three_before = positions[max(cutoff - 3 * FRAMERATE, 0)]

    players = np.zeros((len(now), len(NODE_FEATURES)))
    players[:, 0:2] = smoothed * direction / [HALF_LENGTH_M, HALF_WIDTH_M]
    players[:, 2:4] = velocity * direction / 5
    players[:, 4:6] = np.nan_to_num((smoothed - usual) * direction) / 20
    players[:, 6] = np.isfinite(usual[:, 0])
    players[:, 7:9] = np.nan_to_num((now - three_before) * direction) / 10
    players[:, 9:15] = lqr_change[:, LQR_SHOWN].reshape(len(now), 6) / 10
    players[:home_players, HOME_COLUMN] = 1.0
    players[home_players:, AWAY_COLUMN] = 1.0
    possession = tracking["possession"][cutoff]
    players[:home_players, -1] = possession == 1
    players[home_players:, -1] = possession == 2

    ball = tracking["ball"][cutoff]
    ball_node = np.zeros((1, len(NODE_FEATURES)))
    ball_node[0, 0:2] = ball * direction / [HALF_LENGTH_M, HALF_WIDTH_M]
    ball_node[0, 2:4] = (ball - tracking["ball"][max(cutoff - FRAMERATE, 0)]) * direction / 5
    ball_node[0, 7:9] = (ball - tracking["ball"][max(cutoff - 3 * FRAMERATE, 0)]) * direction / 10
    ball_node[0, BALL_COLUMN] = 1.0

    graph = np.r_[current_control(tracking["control"]) - 0.5, ridge.features_at_cutoff(tracking)[0]]
    return {
        "nodes": np.nan_to_num(np.vstack([players, ball_node])),
        "mask": np.r_[np.isfinite(now[:, 0]), np.isfinite(ball).all()],
        "graph": np.nan_to_num(graph),
        "lqr_change": np.concatenate([lqr_change, np.zeros((1, len(POSITION_KNOTS_S), 2))]),
        "start": smoothed,
        "direction": direction,
        "home_players": home_players,
    }


def tracked_only(graph: dict) -> dict:
    """The graph with its tracked nodes only (in their order): nodes, mask, lqr_change, and `slots`, each kept
    node's index among all nodes."""
    slots = np.flatnonzero(graph["mask"])
    return graph | {
        "nodes": graph["nodes"][slots],
        "mask": graph["mask"][slots],
        "lqr_change": graph["lqr_change"][slots],
        "slots": slots,
    }


def padded(values: list[np.ndarray], fill) -> np.ndarray:
    """(len(values), longest, ...) the arrays `values` (each (length, ...)) stacked, `fill` after each one's end."""
    longest = max(len(value) for value in values)
    result = np.full((len(values), longest, *values[0].shape[1:]), fill, dtype=np.result_type(values[0], type(fill)))
    for index, value in enumerate(values):
        result[index, : len(value)] = value
    return result


def batched(graphs: list[dict]) -> dict[str, np.ndarray]:
    """tracked_only graphs stacked for the network: nodes, mask, graph, lqr_change and slots, padded."""
    return {
        "nodes": padded([graph["nodes"] for graph in graphs], 0.0),
        "mask": padded([graph["mask"] for graph in graphs], False),
        "graph": np.stack([graph["graph"] for graph in graphs]),
        "lqr_change": padded([graph["lqr_change"] for graph in graphs], 0.0),
        "slots": padded([graph["slots"] for graph in graphs], -1),
    }
