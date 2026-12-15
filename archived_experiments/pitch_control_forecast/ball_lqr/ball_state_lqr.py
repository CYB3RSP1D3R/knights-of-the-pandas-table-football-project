"""Option 1: the LQR with the ball in its state. For each player and axis the cost per frame is

    w (p - usual spot)² + w_ball (p - ball)² + acceleration²,

with w = 1e-4 (the LQR's) and w_ball fitted for six groups of players: their distance to the ball at the cutoff (under
15 m, 15-30 m, over 30 m) for the team with and without the ball. The ball keeps its velocity, which fades with time
constant TAU (fitted), so it comes to rest at b_end = b + v_ball tau. Each player heads for the point the static cost
prefers, p* = (w spot + w_ball b_end) / (w + w_ball), and the LQR state is (p - p*, velocity, ball - b_end): the last
part is the ball's remaining movement, which the controller sees coming. With w_ball = 0 this is the plain LQR.

The weights are chosen in every fold on the training matches (cutoffs every 5 s) by the mean position error 1-10 s
after the cutoff, as the LQR's weight is. The forecasts become Voronoi control at 1-10 s, held after, as graph A's.

Run: python archived_experiments/pitch_control_forecast/ball_lqr/ball_state_lqr.py
Writes base_ball_state_lqr.npz and chosen_weights.csv here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from functools import cache

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_are

HERE = Path(__file__).parent
DATA = Path("experiments") / "ball_lqr"  # the data and outputs stay there
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import dataset  # noqa: E402
import harness  # noqa: E402
from graph_data import HALF_LENGTH_M, HALF_WIDTH_M, LQR_WEIGHT, POSITION_KNOTS_S  # noqa: E402
from pitch_control_forecast.fields import FRAMERATE  # noqa: E402

DT = 1 / FRAMERATE
BALL_WEIGHTS = (0.0, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
TAUS_S = (0.5, 1.0, 2.0, 4.0)
BANDS_M = (15.0, 30.0)  # distance bands to the ball: under 15 m, 15-30 m, over 30 m
GROUPS = [f"{team}, {band}" for team in ("with ball", "without ball") for band in ("< 15 m", "15-30 m", "> 30 m")]
FIT_EVERY_S = 5
GRAPHS = {}
build_graphs = base_graph.half_graphs


def cached_half_graphs(fields: dict, cutoffs: np.ndarray) -> dict:
    """base_graph.half_graphs, kept: control_of_positions asks for the same halves many times."""
    key = (id(fields), cutoffs.tobytes())
    if key not in GRAPHS:
        GRAPHS[key] = build_graphs(fields, cutoffs)
    return GRAPHS[key]


base_graph.half_graphs = cached_half_graphs


def player_inputs(data: dict, rows: np.ndarray) -> dict:
    """What the LQR reads for every player node of `rows` (rows, slots), turned (home attacks +x), in metres: the
    smoothed position, velocity and usual spot (the smoothed position without one), the ball and its velocity
    (raw, over the last second), the player's group (index into GROUPS, -1 for no player or no ball), and the actual
    change of position 1-10 s later."""
    nodes = data["nodes"][rows].astype(float)
    scale = np.array([HALF_LENGTH_M, HALF_WIDTH_M])
    is_ball = nodes[..., 17] == 1
    ball = np.where(is_ball[..., None], nodes, 0).sum(axis=1)
    position = nodes[..., :2] * scale
    ball_position = (ball[:, :2] * scale)[:, None]
    player = data["mask"][rows] & ~is_ball
    distance = np.linalg.norm(ball_position - position, axis=-1)
    band = np.digitize(distance, BANDS_M)
    group = np.where(nodes[..., 18] == 1, 0, 3) + band
    return {
        "position": position,
        "velocity": nodes[..., 2:4] * 5,
        "spot": position - nodes[..., 4:6] * 20,
        "ball": np.broadcast_to(ball_position, position.shape),
        "ball velocity": np.broadcast_to((ball[:, 2:4] * 5)[:, None], position.shape),
        "group": np.where(player & is_ball.any(axis=1)[:, None], group, -1),
        "player": player,
        "targets": data["position_targets"][rows].astype(float),
    }


@cache
def knot_transitions(ball_weight: float, tau_s: float) -> np.ndarray:
    """(knots, 3, 3) the closed-loop matrices that move one axis's (p - p*, velocity, ball - b_end) from the cutoff to
    each of POSITION_KNOTS_S."""
    fading = np.exp(-DT / tau_s)
    dynamics = np.array([[1, DT, 0], [0, 1, 0], [0, 0, fading]])
    control = np.array([[DT**2 / 2], [DT], [0]])
    total = LQR_WEIGHT + ball_weight
    cost = np.array([[total, 0, -ball_weight], [0, 0, 0], [-ball_weight, 0, ball_weight]])
    cost_to_go = solve_discrete_are(dynamics, control, cost, np.eye(1))
    gain = np.linalg.solve(np.eye(1) + control.T @ cost_to_go @ control, control.T @ cost_to_go @ dynamics)
    one_second = np.linalg.matrix_power(dynamics - control @ gain, FRAMERATE)
    return np.stack([np.linalg.matrix_power(one_second, knot) for knot in POSITION_KNOTS_S])


def changes(inputs: dict, ball_weight: np.ndarray, tau_s: float) -> np.ndarray:
    """(rows, slots, knots, 2) every player's change of position at the knots, `ball_weight` (rows, slots) each
    player's w_ball (one of BALL_WEIGHTS)."""
    ball_end = inputs["ball"] + inputs["ball velocity"] * DT / (1 - np.exp(-DT / tau_s))
    weight = ball_weight[..., None]
    resting = (LQR_WEIGHT * inputs["spot"] + weight * ball_end) / (LQR_WEIGHT + weight)
    state = np.stack([inputs["position"] - resting, inputs["velocity"], inputs["ball"] - ball_end], axis=-1)
    result = np.zeros((*ball_weight.shape, len(POSITION_KNOTS_S), 2))
    for value in np.unique(ball_weight):
        chosen = ball_weight == value
        moved = np.einsum("nas,kts->nkat", state[chosen], knot_transitions(float(value), tau_s))[..., 0]
        result[chosen] = resting[chosen][:, None] + moved - inputs["position"][chosen][:, None]
    return result


def group_errors(inputs: dict) -> np.ndarray:
    """(rows, TAUS_S, BALL_WEIGHTS, GROUPS, 2) the sum and the count of the players' position errors (m) over the knots
    1-10 s, for every row, time constant, ball weight and group."""
    rows = inputs["position"].shape[0]
    result = np.zeros((rows, len(TAUS_S), len(BALL_WEIGHTS), len(GROUPS), 2))
    for t, tau in enumerate(TAUS_S):
        for w, weight in enumerate(BALL_WEIGHTS):
            error = np.linalg.norm(
                changes(inputs, np.full(inputs["group"].shape, weight), tau) - inputs["targets"], axis=-1
            )
            known = np.isfinite(error) & (inputs["group"] >= 0)[..., None]
            for g in range(len(GROUPS)):
                in_group = known & (inputs["group"] == g)[..., None]
                result[:, t, w, g, 0] = np.where(in_group, error, 0).sum(axis=(1, 2))
                result[:, t, w, g, 1] = in_group.sum(axis=(1, 2))
    return result


def chosen_weights(errors: np.ndarray) -> tuple[float, np.ndarray]:
    """The time constant and every group's ball weight with the lowest mean position error, from `errors` summed over
    the training rows (TAUS_S, BALL_WEIGHTS, GROUPS, 2)."""
    best_by_tau = errors[..., 0].min(axis=1).sum(axis=1) / errors[:, 0, :, 1].sum(axis=1)
    t = int(best_by_tau.argmin())
    mean = errors[t, :, :, 0] / np.maximum(errors[t, :, :, 1], 1)
    return TAUS_S[t], np.array(BALL_WEIGHTS)[mean.argmin(axis=0)]


def control_changes(nb: dict, data: dict, rows: np.ndarray, moved: np.ndarray, current: np.ndarray) -> np.ndarray:
    """(rows, 40) the change of the home control: the Voronoi of the moved players at 1-10 s, held after."""
    knots = base_graph.control_of_positions(nb, data, rows, moved) - current[:, None]
    return np.hstack([knots, np.repeat(knots[:, -1:], 40 - knots.shape[1], axis=1)])


def check_plain_lqr(data: dict) -> None:
    """With w_ball = 0 the forecast must be the LQR's change of position (data["lqr_change"])."""
    rows = np.flatnonzero(data["trained"])[:500]
    inputs = player_inputs(data, rows)
    plain = changes(inputs, np.zeros(inputs["group"].shape), TAUS_S[0])
    player = inputs["player"]
    difference = np.abs(plain[player] - data["lqr_change"][rows][player])
    fresh = (data["lqr_change"][rows][player] == 0).all(axis=(1, 2))  # left where they are by the LQR
    print(f"check, w_ball = 0 vs the LQR: largest difference {difference[~fresh].max():.5f} m", flush=True)


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    check_plain_lqr(data)
    cutoffs = nb["cutoffs"]
    fitted = np.flatnonzero(data["trained"] & (data["cutoff"] % (FIT_EVERY_S * FRAMERATE) == 0))
    errors = group_errors(player_inputs(data, fitted))
    print(f"errors on {len(fitted)} training cutoffs: done", flush=True)

    forecasts, chosen = {}, []
    for left_out in nb["LEFT_OUT"]:
        training = ~np.isin(data["match"][fitted], left_out)
        tau, weights = chosen_weights(errors[training].sum(axis=0))
        chosen.append({"left out": "+".join(left_out), "tau (s)": tau, **dict(zip(GROUPS, weights))})
        for match in left_out:
            scored = cutoffs[cutoffs["match"] == match]
            rows = base_graph.rows_of(data, scored)
            inputs = player_inputs(data, rows)
            ball_weight = np.where(inputs["group"] >= 0, weights[inputs["group"]], 0.0)
            moved = changes(inputs, ball_weight, tau)
            moved = np.where(inputs["player"][..., None, None], moved, 0.0)
            forecasts[left_out, match] = control_changes(nb, data, rows, moved, scored["current control"].to_numpy())
        print(chosen[-1], flush=True)
    np.savez(DATA / "base_ball_state_lqr.npz", **{f"{'+'.join(lo)}__{m}": v for (lo, m), v in forecasts.items()})
    pd.DataFrame(chosen).to_csv(DATA / "chosen_weights.csv", index=False)


if __name__ == "__main__":
    main()
