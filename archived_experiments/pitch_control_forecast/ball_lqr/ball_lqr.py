"""The LQR with the ball, two ways, as alternatives to graph A (same data, folds and Voronoi step):

(a) ball-shifted target: every player's usual spot moves with the ball, target + K (ball) + c, K and c fitted; the
    LQR then steers towards the moved spot, which adds (1 - p_k) (K ball + c) to its change of position at knot k,
    p_k being how much of a position offset the LQR keeps after k seconds;
(b) linear correction: a ridge for every knot 1-10 s and axis adds a correction to the LQR's change of position, from
    the player's offset and distance to the ball, the ball's position and velocity, the player's own position,
    velocity and offset from their usual spot, and whether their team has the ball.

Features and corrections are in each player's own frame (their team attacks towards +x). Along x the model is even in
y and across y it is odd (no constant), so a left-right mirror of the pitch mirrors the forecast.

Run: python archived_experiments/pitch_control_forecast/ball_lqr/ball_lqr.py
Writes base_ball_lqr_a.npz and base_ball_lqr_b.npz (the notebook's format) and fitted_shift.csv here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = Path("experiments") / "ball_lqr"  # the data and outputs stay there
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import dataset  # noqa: E402
import harness  # noqa: E402
from graph_data import HALF_LENGTH_M, HALF_WIDTH_M, LQR_WEIGHT, POSITION_KNOTS_S  # noqa: E402
from pitch_control_forecast import lqr  # noqa: E402

RIDGE_ALPHA = 1.0  # on standardised features
GRAPHS = {}  # half_graphs of a half at given cutoffs, kept: control_of_positions asks for the same ones many times
build_graphs = base_graph.half_graphs


def cached_half_graphs(fields: dict, cutoffs: np.ndarray) -> dict:
    key = (id(fields), cutoffs.tobytes())
    if key not in GRAPHS:
        GRAPHS[key] = build_graphs(fields, cutoffs)
    return GRAPHS[key]


base_graph.half_graphs = cached_half_graphs
X_FEATURES = ["ball x", "ball dx", "ball vx", "ball change x 3 s", "x", "vx", "offset x"]
X_FEATURES += ["ball dx × has ball", "ball vx × has ball"]
EVEN_FEATURES = ["distance to ball", "has ball", "distance × has ball", "has usual position"]
Y_FEATURES = ["ball y", "ball dy", "ball vy", "ball change y 3 s", "y", "vy", "offset y"]
Y_FEATURES += ["ball dy × has ball", "ball vy × has ball"]


def keep_share() -> np.ndarray:
    """(knots,) p_k: the share of a position offset the LQR keeps k = 1-10 s later (its position-to-position gain)."""
    return np.array([step[0, 0] for step in lqr.transitions(LQR_WEIGHT)])[POSITION_KNOTS_S - 1]


def player_features(nodes: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """The features of every player node (rows, slots) in their own frame, and `side` (+1 home, -1 away) that turns
    the home frame into it; the ball's node and empty slots get NaN."""
    is_ball = nodes[..., 17] == 1
    ball = np.where(is_ball[..., None], nodes, 0).sum(axis=1)
    has_ball_node = is_ball.any(axis=1)[:, None]
    side = np.where(nodes[..., 16] == 1, -1.0, 1.0)
    player = mask & ~is_ball & has_ball_node

    def own(values: np.ndarray, scale: float) -> np.ndarray:
        return np.where(player, values * scale * side, np.nan)

    position = {
        axis: own(nodes[..., column], scale)
        for axis, column, scale in (("x", 0, HALF_LENGTH_M), ("y", 1, HALF_WIDTH_M))
    }
    ball_at = {
        axis: own(ball[:, None, column], scale)
        for axis, column, scale in (("x", 0, HALF_LENGTH_M), ("y", 1, HALF_WIDTH_M))
    }
    has_ball = np.where(player, nodes[..., 18], np.nan)
    columns = {"side": side, "player": player, "has ball": has_ball, "has usual position": nodes[..., 6]}
    for axis, index in (("x", 0), ("y", 1)):
        delta = ball_at[axis] - position[axis]
        columns[f"ball {axis}"] = ball_at[axis]
        columns[f"ball d{axis}"] = delta
        columns[f"ball v{axis}"] = own(ball[:, None, 2 + index], 5)
        columns[f"ball change {axis} 3 s"] = own(ball[:, None, 7 + index], 10)
        columns[axis] = position[axis]
        columns[f"v{axis}"] = own(nodes[..., 2 + index], 5)
        columns[f"offset {axis}"] = own(nodes[..., 4 + index], 20)
        columns[f"ball d{axis} × has ball"] = delta * has_ball
        columns[f"ball v{axis} × has ball"] = columns[f"ball v{axis}"] * has_ball
    columns["distance to ball"] = np.hypot(columns["ball dx"], columns["ball dy"])
    columns["distance × has ball"] = columns["distance to ball"] * has_ball
    return columns


def residuals(data: dict, rows: np.ndarray, side: np.ndarray) -> np.ndarray:
    """(rows, slots, knots, 2) the players' actual change of position minus the LQR's, in their own frame."""
    return (data["position_targets"][rows] - data["lqr_change"][rows]) * side[..., None, None]


class Ridge:
    """A ridge on standardised features, with or without a constant."""

    def __init__(self, alpha: float, constant: bool):
        self.alpha, self.constant = alpha, constant

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "Ridge":
        self.mean = features.mean(axis=0) if self.constant else np.zeros(features.shape[1])
        self.scale = features.std(axis=0) + 1e-9
        design = (features - self.mean) / self.scale
        if self.constant:
            design = np.column_stack([np.ones(len(design)), design])
        penalty = self.alpha * np.eye(design.shape[1])
        if self.constant:
            penalty[0, 0] = 0.0
        self.coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        design = (features - self.mean) / self.scale
        if self.constant:
            design = np.column_stack([np.ones(len(design)), design])
        return design @ self.coefficients


def stacked(columns: dict, names: list[str], where: np.ndarray) -> np.ndarray:
    """(players, features) the columns `names` at the player nodes `where`."""
    return np.column_stack([columns[name][where] for name in names])


class LinearCorrection:
    """Option (b): one ridge per knot and axis on the player's features."""

    def fit(self, data: dict, rows: np.ndarray) -> "LinearCorrection":
        columns = player_features(data["nodes"][rows], data["mask"][rows])
        targets = residuals(data, rows, columns["side"])
        self.models = []
        for knot in range(len(POSITION_KNOTS_S)):
            known = columns["player"] & np.isfinite(targets[:, :, knot]).all(axis=-1)
            along = Ridge(RIDGE_ALPHA, True).fit(
                stacked(columns, X_FEATURES + EVEN_FEATURES, known), targets[:, :, knot, 0][known]
            )
            across = Ridge(RIDGE_ALPHA, False).fit(stacked(columns, Y_FEATURES, known), targets[:, :, knot, 1][known])
            self.models.append((along, across))
        return self

    def correction(self, data: dict, rows: np.ndarray) -> np.ndarray:
        """(rows, slots, knots, 2) the correction in the home frame (turned), 0 at the ball's and empty nodes."""
        columns = player_features(data["nodes"][rows], data["mask"][rows])
        player = columns["player"]
        result = np.zeros((*player.shape, len(POSITION_KNOTS_S), 2))
        for knot, (along, across) in enumerate(self.models):
            result[:, :, knot, 0][player] = along.predict(stacked(columns, X_FEATURES + EVEN_FEATURES, player))
            result[:, :, knot, 1][player] = across.predict(stacked(columns, Y_FEATURES, player))
        return result * columns["side"][..., None, None]


class ShiftedTarget:
    """Option (a): the usual spot moved by K ball + c (K and c for the team with and without the ball), fitted by least
    squares on every knot at once, each knot's correction being (1 - p_k) times the shift."""

    X_SHIFT = ["ball x", "ball x × has ball", "has ball"]  # plus a constant
    Y_SHIFT = ["ball y", "ball y × has ball"]

    def fit(self, data: dict, rows: np.ndarray) -> "ShiftedTarget":
        columns = self.shift_columns(data, rows)
        targets = residuals(data, rows, columns["side"])
        moved = 1 - keep_share()
        self.coefficients = []
        for axis, names, constant in ((0, self.X_SHIFT, True), (1, self.Y_SHIFT, False)):
            designs, values = [], []
            for knot in range(len(POSITION_KNOTS_S)):
                known = columns["player"] & np.isfinite(targets[:, :, knot, axis])
                features = stacked(columns, names, known)
                if constant:
                    features = np.column_stack([np.ones(len(features)), features])
                designs.append(moved[knot] * features)
                values.append(targets[:, :, knot, axis][known])
            self.coefficients.append(np.linalg.lstsq(np.vstack(designs), np.concatenate(values), rcond=None)[0])
        return self

    def shift_columns(self, data: dict, rows: np.ndarray) -> dict:
        columns = player_features(data["nodes"][rows], data["mask"][rows])
        columns["ball x × has ball"] = columns["ball x"] * columns["has ball"]
        columns["ball y × has ball"] = columns["ball y"] * columns["has ball"]
        return columns

    def correction(self, data: dict, rows: np.ndarray) -> np.ndarray:
        columns = self.shift_columns(data, rows)
        player = columns["player"]
        moved = 1 - keep_share()
        result = np.zeros((*player.shape, len(POSITION_KNOTS_S), 2))
        for axis, names, constant in ((0, self.X_SHIFT, True), (1, self.Y_SHIFT, False)):
            features = stacked(columns, names, player)
            if constant:
                features = np.column_stack([np.ones(len(features)), features])
            shift = features @ self.coefficients[axis]
            for knot in range(len(POSITION_KNOTS_S)):
                result[:, :, knot, axis][player] = moved[knot] * shift
        return result * columns["side"][..., None, None]

    def table(self) -> pd.Series:
        names = ["x: constant (m)", *(f"x: {name}" for name in self.X_SHIFT), *(f"y: {name}" for name in self.Y_SHIFT)]
        return pd.Series(np.concatenate(self.coefficients), index=names)


def control_changes(nb: dict, data: dict, rows: np.ndarray, changes: np.ndarray, current: np.ndarray) -> np.ndarray:
    """(rows, 40) the change of the home control: the Voronoi of the moved players at 1-10 s, held after."""
    knots = base_graph.control_of_positions(nb, data, rows, changes) - current[:, None]
    return np.hstack([knots, np.repeat(knots[:, -1:], 40 - knots.shape[1], axis=1)])


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    cutoffs = nb["cutoffs"]
    check = nb["MATCHES"][0]
    scored = cutoffs[cutoffs["match"] == check]
    rows = base_graph.rows_of(data, scored)
    plain = control_changes(nb, data, rows, data["lqr_change"][rows], scored["current control"].to_numpy())
    reference = nb["forecasts"]["LQR"][(check,), check]
    print(
        f"check, no correction vs the cached LQR: largest difference {100 * np.abs(plain[:, :10] - reference[:, :10]).max():.4f} pp"
    )

    forecasts, shifts = {"a": {}, "b": {}}, []
    for left_out in nb["LEFT_OUT"]:
        training = np.flatnonzero(data["trained"] & ~np.isin(data["match"], left_out))
        models = {"a": ShiftedTarget().fit(data, training), "b": LinearCorrection().fit(data, training)}
        shifts.append(models["a"].table().rename("+".join(left_out)))
        for match in left_out:
            scored = cutoffs[cutoffs["match"] == match]
            rows = base_graph.rows_of(data, scored)
            current = scored["current control"].to_numpy()
            for name, model in models.items():
                moved = data["lqr_change"][rows] + model.correction(data, rows)
                forecasts[name][left_out, match] = control_changes(nb, data, rows, moved, current)
        print(f"left out {'+'.join(left_out)}: done", flush=True)
    for name, by_fold in forecasts.items():
        np.savez(DATA / f"base_ball_lqr_{name}.npz", **{f"{'+'.join(lo)}__{m}": v for (lo, m), v in by_fold.items()})
    shifts = pd.DataFrame(shifts)
    shifts.to_csv(DATA / "fitted_shift.csv")
    print(shifts.describe().loc[["mean", "min", "max"]].round(3).T.to_string())


if __name__ == "__main__":
    main()
