"""The LQRs extended with the C features (graph_models/c_features.py: 18 hand-made features of where the
players and the ball are). As option (b) of ball_lqr/ball_lqr.py, a ridge per knot 1-10 s and axis
corrects every player's LQR change of position, here from the player's and the ball's features as (b) and, extended,
import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from the C features too, turned into the player's own frame (own team's values and the opponent's). Both for the LQR
(weight 1e-4) and the slow LQR (1e-5); the corrected positions give the Voronoi control, held after 10 s.

The C features do not change under a left-right mirror, so they enter the ridge along x only (the one across y is odd
in y, with no constant).

Then scored as screen.py scores: each model alone, and in the first stage of the four (slow LQR, ridge with C,
graph A, graph B) with the chosen second stage, with and without graph B blended in at 11-40 s.

Run: python archived_experiments/pitch_control_forecast/lqr_c/lqr_c.py
Writes base_<variant>.npz (the notebook's format), band_errors.csv and matches_worse.csv here."""

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = Path("experiments") / "lqr_c"  # the data and outputs stay there
sys.path.insert(0, str(HERE.parent / "ball_lqr"))
sys.path.insert(0, str(HERE.parent / "second_stage_candidates"))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import ball_lqr  # noqa: E402
import base_graph  # noqa: E402
import c_features  # noqa: E402
import combined  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402
from graph_data import POSITION_KNOTS_S, usual_positions  # noqa: E402

from pitch_control_forecast import lqr  # noqa: E402
from pitch_control_forecast.fields import END_WEIGHTS, kinematics_at  # noqa: E402

SLOW_WEIGHT = 1e-5
SLOW_CACHE = DATA / "slow_lqr_change.npy"
PAIRED = ["last line x", "length", "width", "nearest to ball (m)", "within 10 m of ball", "goal-side of ball"]
PAIRED += ["marking distance (m)"]
HOME_FAVOURING = c_features.FEATURES[14:]  # changes of the home control: the own team's share in its own frame
C_OWN = [f"{whose} {name}" for name in PAIRED for whose in ("own", "opponent")] + HOME_FAVOURING
VARIANTS = {  # name: (LQR, with the C features)
    "LQR + ball": ("LQR", False),
    "LQR + ball + C": ("LQR", True),
    "LQR slow + ball": ("LQR slow", False),
    "LQR slow + ball + C": ("LQR slow", True),
}
THE_FOUR = ["LQR slow", "ridge + C", "graph A", "graph B"]


def half_lqr_change(fields: dict, cutoffs: np.ndarray, direction: np.ndarray, weight: float) -> np.ndarray:
    """(cutoffs, players + 1, knots, 2) the LQR's change of position at POSITION_KNOTS_S, turned, in the original node
    order with the ball's last (zero), as graph_data.half_graphs computes it for its own weight."""
    positions = np.concatenate([fields["home"], fields["away"]], axis=1)
    now = positions[cutoffs]
    smoothed = kinematics_at(positions, cutoffs, END_WEIGHTS["position"])
    velocity = np.nan_to_num(kinematics_at(positions, cutoffs, END_WEIGHTS["velocity"]))
    fresh = np.isnan(smoothed[..., 0])
    smoothed = np.where(np.isfinite(smoothed), smoothed, now)
    usual = usual_positions(positions, cutoffs)
    target = np.where(np.isfinite(usual), usual, smoothed)
    state = np.stack([smoothed - target, velocity], axis=-1)
    steered = target + np.stack([state @ step.T for step in lqr.transitions(weight)])[..., 0]
    change = np.nan_to_num(np.moveaxis(steered[POSITION_KNOTS_S - 1] - smoothed, 0, 2)) * direction[:, None, None, None]
    change[fresh] = 0.0
    return np.concatenate([change, np.zeros_like(change[:, :1])], axis=1)


def slow_lqr_change(halves: dict, data: dict) -> np.ndarray:
    """(rows, slots, knots, 2) the slow LQR's change of position at every row of the graph data, in its node slots
    (as data["lqr_change"] for the LQR); cached in SLOW_CACHE."""
    if SLOW_CACHE.exists():
        return np.load(SLOW_CACHE)
    result = np.zeros(data["lqr_change"].shape, dtype=np.float32)
    for match, half in dict.fromkeys(zip(data["match"], data["half"])):
        rows = np.flatnonzero((data["match"] == match) & (data["half"] == half))
        original = half_lqr_change(halves[match, half], data["cutoff"][rows], data["direction"][rows], SLOW_WEIGHT)
        slots = data["slots"][rows]
        picked = np.take_along_axis(original, np.maximum(slots, 0)[:, :, None, None], axis=1)
        result[rows] = np.where((slots >= 0)[:, :, None, None], picked, 0.0)
    np.save(SLOW_CACHE, result)
    return result


def own_frame_c(c_rows: np.ndarray, side: np.ndarray) -> dict[str, np.ndarray]:
    """C_OWN for every node (rows, slots) from the C features of each row (home frame) and the node's side."""
    column = {name: c_rows[:, index][:, None] for index, name in enumerate(c_features.FEATURES)}
    home = side > 0
    columns = {}
    for name in PAIRED:
        mine = np.where(home, column[f"home {name}"], column[f"away {name}"])
        theirs = np.where(home, column[f"away {name}"], column[f"home {name}"])
        if name == "last line x":  # along x: into the player's own frame
            mine, theirs = mine * side, theirs * side
        columns[f"own {name}"], columns[f"opponent {name}"] = mine, theirs
    for name in HOME_FAVOURING:
        columns[name] = column[name] * side
    return columns


class CorrectedLQR(ball_lqr.LinearCorrection):
    """Option (b) of ball_lqr.py on a given LQR's changes, its ridge along x also on C_OWN if `with_c`."""

    def __init__(self, lqr_change: np.ndarray, c_all: np.ndarray, with_c: bool):
        self.lqr_change, self.c_all, self.with_c = lqr_change, c_all, with_c
        self.x_names = ball_lqr.X_FEATURES + ball_lqr.EVEN_FEATURES + (C_OWN if with_c else [])

    def columns(self, data: dict, rows: np.ndarray) -> dict:
        columns = ball_lqr.player_features(data["nodes"][rows], data["mask"][rows])
        columns["player"] = columns["player"] & np.isfinite(self.c_all[rows]).all(axis=1)[:, None]
        return columns | own_frame_c(self.c_all[rows], columns["side"])

    def fit(self, data: dict, rows: np.ndarray) -> "CorrectedLQR":
        columns = self.columns(data, rows)
        targets = (data["position_targets"][rows] - self.lqr_change[rows]) * columns["side"][..., None, None]
        self.models = []
        for knot in range(len(POSITION_KNOTS_S)):
            known = columns["player"] & np.isfinite(targets[:, :, knot]).all(axis=-1)
            along = ball_lqr.Ridge(ball_lqr.RIDGE_ALPHA, True).fit(
                ball_lqr.stacked(columns, self.x_names, known), targets[:, :, knot, 0][known]
            )
            across = ball_lqr.Ridge(ball_lqr.RIDGE_ALPHA, False).fit(
                ball_lqr.stacked(columns, ball_lqr.Y_FEATURES, known), targets[:, :, knot, 1][known]
            )
            self.models.append((along, across))
        return self

    def moved(self, data: dict, rows: np.ndarray) -> np.ndarray:
        """(rows, slots, knots, 2) the corrected change of position, turned; the LQR's alone where not corrected."""
        columns = self.columns(data, rows)
        player = columns["player"]
        correction = np.zeros((*player.shape, len(POSITION_KNOTS_S), 2))
        for knot, (along, across) in enumerate(self.models):
            correction[:, :, knot, 0][player] = along.predict(ball_lqr.stacked(columns, self.x_names, player))
            correction[:, :, knot, 1][player] = across.predict(ball_lqr.stacked(columns, ball_lqr.Y_FEATURES, player))
        return self.lqr_change[rows] + correction * columns["side"][..., None, None]


def variant_forecasts(nb: dict, data: dict, changes: dict, c_all: np.ndarray) -> dict[str, dict]:
    """{variant: out-of-fold forecasts in the notebook's format}, read from base_<variant>.npz if made before."""
    paths = {name: DATA / f"base_{name.replace(' ', '_').replace('+', 'and')}.npz" for name in VARIANTS}
    if all(path.exists() for path in paths.values()):
        return {name: evaluate.load_forecasts(path) for name, path in paths.items()}
    forecasts = {name: {} for name in VARIANTS}
    for left_out in nb["LEFT_OUT"]:
        training = np.flatnonzero(data["trained"] & ~np.isin(data["match"], left_out))
        models = {
            name: CorrectedLQR(changes[base], c_all, with_c).fit(data, training)
            for name, (base, with_c) in VARIANTS.items()
        }
        for match in left_out:
            scored = nb["cutoffs"][nb["cutoffs"]["match"] == match]
            rows = base_graph.rows_of(data, scored)
            current = scored["current control"].to_numpy()
            for name, model in models.items():
                forecasts[name][left_out, match] = ball_lqr.control_changes(
                    nb, data, rows, model.moved(data, rows), current
                )
        print(f"left out {'+'.join(left_out)}: done", flush=True)
    for name, by_fold in forecasts.items():
        np.savez(paths[name], **{f"{'+'.join(lo)}__{m}": value for (lo, m), value in by_fold.items()})
    return forecasts


def check_slow(nb: dict, data: dict, slow: np.ndarray) -> None:
    """Print how far the uncorrected slow LQR here is from the notebook's cached one, at 1-10 s on one match."""
    match = nb["MATCHES"][0]
    scored = nb["cutoffs"][nb["cutoffs"]["match"] == match]
    rows = base_graph.rows_of(data, scored)
    plain = ball_lqr.control_changes(nb, data, rows, slow[rows], scored["current control"].to_numpy())
    reference = nb["forecasts"]["LQR slow"][(match,), match]
    print(
        f"check, slow LQR vs the cached one: largest difference {100 * np.abs(plain - reference)[:, :10].max():.4f} pp"
    )


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    slow = slow_lqr_change(nb["halves"], data)
    check_slow(nb, data, slow)
    nb["forecasts"]["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        nb["forecasts"][f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))
    nb["forecasts"] |= variant_forecasts(nb, data, {"LQR": data["lqr_change"], "LQR slow": slow}, c_all)

    scores = []
    for name in ["LQR", "LQR slow", *VARIANTS]:
        scores.append(screen.band_scores(nb, f"alone: {name}", screen.held_out(nb["forecasts"][name], nb)))
    first_stages = {
        "the four": THE_FOUR,
        "the four, slow LQR + ball": ["LQR slow + ball", *THE_FOUR[1:]],
        "the four, slow LQR + ball + C": ["LQR slow + ball + C", *THE_FOUR[1:]],
        "the four + (LQR + ball)": [*THE_FOUR, "LQR + ball"],
        "the four + (LQR + ball + C)": [*THE_FOUR, "LQR + ball + C"],
        "the four, slow LQR + ball + C, + (LQR + ball + C)": ["LQR slow + ball + C", *THE_FOUR[1:], "LQR + ball + C"],
    }
    graph_b = screen.held_out(nb["forecasts"]["graph B"], nb)
    for label, names in first_stages.items():
        forecast = combined.two_stage_held_out(nb, names)
        scores.append(screen.band_scores(nb, label, forecast))
        scores.append(screen.band_scores(nb, f"{label}, B blended in", screen.blended(nb, forecast, graph_b)[0]))
        print(f"{label}: done", flush=True)
    scores = pd.concat(scores)
    table = nb["pooled"](scores)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), "the four, B blended in")
    table.to_csv(DATA / "band_errors.csv", index=False)
    worse.to_csv(DATA / "matches_worse.csv")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(worse.to_string())


if __name__ == "__main__":
    main()
