"""Option 2: option 1 (ball_state_lqr.py) for all players at once, plus marking. For each axis the cost per frame is

    sum over players of [w (p - usual spot)² + w_ball (p - ball)² + acceleration²]
    + w_mark × sum over players of (p - p of their nearest opponent)²,

the last term only for an opponent within MARK_RADIUS_M at the cutoff. The marking term couples the players, so the
LQR runs on all of them together: state (every p - p*, every velocity, ball - b_end), p* the static optimum. With
w_mark = 0 it is option 1. w_ball and the ball's time constant are option 1's for the same fold (chosen_weights.csv);
w_mark is chosen in every fold on the training matches (cutoffs every 5 s) by the mean position error 1-10 s after
the cutoff. The forecasts become Voronoi control at 1-10 s, held after.

Run after ball_state_lqr.py: python archived_experiments/pitch_control_forecast/ball_lqr/joint_lqr.py
Writes base_joint_lqr.npz and chosen_mark_weights.csv here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_are

HERE = Path(__file__).parent
DATA = Path("experiments") / "ball_lqr"  # the data and outputs stay there
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import ball_state_lqr as option1  # noqa: E402
import base_graph  # noqa: E402
import dataset  # noqa: E402
import harness  # noqa: E402
from graph_data import LQR_WEIGHT, POSITION_KNOTS_S  # noqa: E402

MARK_WEIGHTS = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
MARK_RADIUS_M = 10.0
WORKERS = 8


def marking_matrix(position: np.ndarray, home: np.ndarray) -> np.ndarray:
    """(players, players) L = sum over players i with an opponent j within MARK_RADIUS_M of (e_i - e_j)(e_i - e_j)ᵀ,
    j the nearest one, so that pᵀ L p = sum of (p_i - p_j)²."""
    distance = np.linalg.norm(position[:, None] - position[None], axis=-1)
    distance[home[:, None] == home[None]] = np.inf
    nearest = distance.argmin(axis=1)
    close = distance[np.arange(len(position)), nearest] <= MARK_RADIUS_M
    matrix = np.zeros((len(position), len(position)))
    for player in np.flatnonzero(close):
        pair = np.zeros(len(position))
        pair[player], pair[nearest[player]] = 1.0, -1.0
        matrix += np.outer(pair, pair)
    return matrix


def joint_changes(row: dict, tau_s: float, mark_weight: float) -> np.ndarray:
    """(players, knots, 2) the changes of position of the players of one cutoff (`row`: option 1's inputs of its
    players, with their w_ball and team) under the joint LQR."""
    position, velocity, spot, ball_weight = row["position"], row["velocity"], row["spot"], row["ball weight"]
    players = len(position)
    fading = np.exp(-option1.DT / tau_s)
    ball_end = row["ball"] + row["ball velocity"] * option1.DT / (1 - fading)
    coupling = LQR_WEIGHT * np.eye(players) + np.diag(ball_weight) + mark_weight * marking_matrix(position, row["home"])
    resting = np.linalg.solve(coupling, LQR_WEIGHT * spot + ball_weight[:, None] * ball_end)
    size = 2 * players + 1
    dynamics = np.eye(size)
    dynamics[:players, players : 2 * players] = option1.DT * np.eye(players)
    dynamics[-1, -1] = fading
    control = np.zeros((size, players))
    control[:players] = option1.DT**2 / 2 * np.eye(players)
    control[players : 2 * players] = option1.DT * np.eye(players)
    cost = np.zeros((size, size))
    cost[:players, :players] = coupling
    cost[:players, -1] = cost[-1, :players] = -ball_weight
    cost[-1, -1] = ball_weight.sum()
    cost_to_go = solve_discrete_are(dynamics, control, cost, np.eye(players))
    gain = np.linalg.solve(np.eye(players) + control.T @ cost_to_go @ control, control.T @ cost_to_go @ dynamics)
    one_second = np.linalg.matrix_power(dynamics - control @ gain, option1.FRAMERATE)
    state = np.vstack([position - resting, velocity, row["ball"] - ball_end])  # (size, 2): one column per axis
    result = np.empty((players, len(POSITION_KNOTS_S), 2))
    for knot in range(len(POSITION_KNOTS_S)):
        state = one_second @ state
        result[:, knot] = resting + state[:players] - position
    return result


def row_inputs(inputs: dict, nodes: np.ndarray, r: int, ball_weights: np.ndarray) -> dict:
    """Option 1's inputs of the players of row `r`, their w_ball (by group) and whether they play at home."""
    player = np.flatnonzero(inputs["player"][r])
    group = inputs["group"][r, player]
    return {
        "slots": player,
        "position": inputs["position"][r, player],
        "velocity": inputs["velocity"][r, player],
        "spot": inputs["spot"][r, player],
        "ball": inputs["ball"][r, 0],
        "ball velocity": inputs["ball velocity"][r, 0],
        "ball weight": np.where(group >= 0, ball_weights[group], 0.0),
        "home": nodes[r, player, 15] == 1,
        "targets": inputs["targets"][r, player],
    }


def row_task(task: tuple) -> list:
    """For one row and every mark weight: the sum and count of position errors, and the changes if `keep`."""
    row, tau_s, keep = task
    results = []
    for mark_weight in MARK_WEIGHTS:
        change = joint_changes(row, tau_s, mark_weight)
        error = np.linalg.norm(change - row["targets"], axis=-1)
        known = np.isfinite(error)
        results.append((error[known].sum(), known.sum(), change if keep else None))
    return results


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    cutoffs = nb["cutoffs"]
    chosen = pd.read_csv(DATA / "chosen_weights.csv")
    fitted = np.flatnonzero(data["trained"] & (data["cutoff"] % (option1.FIT_EVERY_S * option1.FRAMERATE) == 0))
    scored = base_graph.rows_of(data, cutoffs)
    every_row = np.union1d(fitted, scored)
    inputs = option1.player_inputs(data, every_row)
    nodes = data["nodes"][every_row]
    position_of = {row: index for index, row in enumerate(every_row)}
    scored_rows = set(scored)

    settings = chosen[["tau (s)", *option1.GROUPS]].drop_duplicates().reset_index(drop=True)
    print(f"{len(settings)} distinct option-1 settings over the folds", flush=True)
    forecasts, marks = {}, []
    for _, setting in settings.iterrows():
        tau, ball_weights = float(setting["tau (s)"]), setting[option1.GROUPS].to_numpy(float)
        folds = chosen[(chosen[["tau (s)", *option1.GROUPS]] == setting.to_numpy()).all(axis=1)]
        tasks = [(row_inputs(inputs, nodes, position_of[r], ball_weights), tau, r in scored_rows) for r in every_row]
        with Pool(WORKERS) as pool:
            results = pool.map(row_task, tasks, chunksize=20)
        errors = np.array([[(total, count) for total, count, _ in result] for result in results])  # rows, marks, 2
        if len(marks) == 0:
            check = [r for r, task in enumerate(tasks) if task[2]][:200]
            plain = option1.changes(inputs, np.where(inputs["group"] >= 0, ball_weights[inputs["group"]], 0.0), tau)
            gap = max(np.abs(results[r][0][2] - plain[r, tasks[r][0]["slots"]]).max() for r in check)
            print(f"check, w_mark = 0 vs option 1: largest difference {gap:.6f} m", flush=True)
        for left_out in folds["left out"]:
            left_out = tuple(left_out.split("+"))
            training = np.isin(every_row, fitted) & ~np.isin(data["match"][every_row], left_out)
            totals = errors[training].sum(axis=0)
            best = int((totals[:, 0] / totals[:, 1]).argmin())
            marks.append({"left out": "+".join(left_out), "w_mark": MARK_WEIGHTS[best]})
            for match in left_out:
                match_scored = cutoffs[cutoffs["match"] == match]
                rows = base_graph.rows_of(data, match_scored)
                moved = np.zeros((len(rows), *data["lqr_change"].shape[1:]))
                for index, r in enumerate(rows):
                    task = tasks[position_of[r]]
                    moved[index, task[0]["slots"]] = results[position_of[r]][best][2]
                current = match_scored["current control"].to_numpy()
                forecasts[left_out, match] = option1.control_changes(nb, data, rows, moved, current)
            print(marks[-1], flush=True)
    np.savez(DATA / "base_joint_lqr.npz", **{f"{'+'.join(lo)}__{m}": v for (lo, m), v in forecasts.items()})
    pd.DataFrame(marks).to_csv(DATA / "chosen_mark_weights.csv", index=False)


if __name__ == "__main__":
    main()
