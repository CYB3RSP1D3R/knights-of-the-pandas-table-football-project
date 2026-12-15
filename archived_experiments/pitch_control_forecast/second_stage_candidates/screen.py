"""Screen candidates for a stacked second stage: for each one, blend it with the chosen model at 11-40 s after the
cutoff (one weight per second of depth, fitted on the other matches' held-out forecasts) and score the blend with the
spec's band errors. Also each candidate's own error and how much its errors move with the chosen model's.

Every forecast here is held out: the chosen model's comes from its fold in control_stacking.ipynb (rebuilt through
graph_models/harness.py), the candidates' from base models fitted without the match. The blend weights for
a match are fitted on the five other matches' held-out forecasts, whose models saw that match: a small leak, fine for
a screen. Writes screen.csv and blend_weights.csv here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = Path("experiments") / "second_stage_candidates"  # the data and outputs stay there
sys.path.insert(0, str(HERE.parent / "graph_models"))
import harness  # noqa: E402
from pitch_control_forecast.fields import FRAMERATE, home_control  # noqa: E402

FIRST_KNOTS = 10
GROUPS = {"10-20 s": slice(10, 20), "20-30 s": slice(20, 30), "30-40 s": slice(30, 40)}  # knot columns 11-40 s
WEIGHT_GRID = np.linspace(0, 1, 21)
MIN_USUAL_S = 300  # as the LQR's MIN_HISTORY_S
MIN_SITUATION_S = 120
CACHED = ["LQR", "LQR slow", "LQR fast", "ridge", "trees", "trend", "mean return", "ridge on absolute error"]
CACHED += ["ridge with positions"]
GRAPH_B = Path("experiments") / "graph_models" / "base_graph_B.npz"


def chosen_held_out(nb: dict) -> np.ndarray:
    """(cutoffs, 40) the chosen model's forecast change of every cutoff, each from the fold that holds out its match."""
    forecast = np.full(nb["targets"].shape, np.nan)
    for test_match in nb["MATCHES"]:
        stacked = nb["stack_forecasts"](test_match, nb["PRUNED"], nb["PerHorizonWeights"], nb["FIRST_KNOTS"])
        inputs = nb["second_stage_inputs"](stacked)
        extra = nb["chosen_extra"](inputs, test_match, "linear, all features", False)
        joined = nb["joined"](inputs, nb["second_stage_changes"](inputs, extra))
        forecast[inputs["positions"][inputs["test"]]] = joined[inputs["test"]]
        print(f"chosen model, held out {test_match}", flush=True)
    return forecast


def held_out(by_fold: dict, nb: dict) -> np.ndarray:
    """(cutoffs, 40) a base model's forecast change of every cutoff, from the model fitted without its match."""
    forecast = np.full(nb["targets"].shape, np.nan)
    for match in nb["MATCHES"]:
        forecast[np.flatnonzero(nb["cutoffs"]["match"] == match)] = by_fold[(match,), match]
    return forecast


def load_graph_b(path: Path) -> dict:
    """Graph B's out-of-fold forecasts in the notebook's {(left out, match): changes} format."""
    with np.load(path, allow_pickle=False) as saved:
        return {(tuple(key.split("__")[0].split("+")), key.split("__")[1]): saved[key] for key in saved.files}


def spot_positions(positions: np.ndarray, keep: np.ndarray, now: np.ndarray, minimum_s: int) -> np.ndarray:
    """(players, 2) each player's mean position over the samples `keep` of `positions` (seconds, players, 2), or
    `now` for a player with fewer than `minimum_s` of them."""
    counts = np.isfinite(positions[keep, :, 0]).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # players never tracked: their mean is NaN, replaced below
        mean = np.nanmean(positions[keep], axis=0)
    return np.where((counts >= minimum_s)[:, None], mean, now)


def spot_controls(fields: dict, cutoff: int) -> tuple[float, float]:
    """The home Voronoi control of every player at their usual spot (mean position once a second over the half so
    far), and at their spot of the current situation (their mean while the team in possession at the cutoff had the
    ball, the usual spot if too few such seconds). Players not on the pitch at the cutoff are left out."""
    seconds = np.arange(cutoff % FRAMERATE, cutoff + 1, FRAMERATE)
    possession = fields["possession"][seconds]
    known = fields["possession"][: cutoff + 1]
    known = known[known > 0]
    current = known[-1] if len(known) else 0
    teams = {}
    for side in ("home", "away"):
        positions, now = fields[side][seconds], fields[side][cutoff]
        usual = spot_positions(positions, np.ones(len(seconds), bool), now, MIN_USUAL_S)
        situation = spot_positions(positions, possession == current, usual, MIN_SITUATION_S) if current else usual
        on_pitch = np.isfinite(now[:, 0])[:, None]
        teams[side] = (np.where(on_pitch, usual, np.nan), np.where(on_pitch, situation, np.nan))
    usual_control = home_control(teams["home"][0][None], teams["away"][0][None], fields["pitch_bounds"])[0]
    situation_control = home_control(teams["home"][1][None], teams["away"][1][None], fields["pitch_bounds"])[0]
    return usual_control, situation_control


def spot_forecasts(nb: dict) -> dict[str, np.ndarray]:
    """(cutoffs, 40) the change to the usual-spot and to the situation-spot control, the same at every depth."""
    rows = nb["cutoffs"][["match", "half", "cutoff", "current control"]].to_numpy()
    controls = np.array([spot_controls(nb["halves"][match, half], cutoff) for match, half, cutoff, _ in rows])
    change = controls - rows[:, 3:4].astype(float)
    return {
        name: np.repeat(change[:, [column]], 40, axis=1) for column, name in enumerate(["usual spot", "situation spot"])
    }


def blend_weights(chosen: np.ndarray, candidate: np.ndarray, targets: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(40,) the candidate's weight at each knot after the first stage, out of WEIGHT_GRID, with the lowest mean
    absolute error of (1 - w) chosen + w candidate on `rows`; 0 over the first FIRST_KNOTS knots."""
    weights = np.zeros(chosen.shape[1])
    for knot in range(FIRST_KNOTS, chosen.shape[1]):
        known = rows & np.isfinite(targets[:, knot])
        mixed = (1 - WEIGHT_GRID) * chosen[known, knot, None] + WEIGHT_GRID * candidate[known, knot, None]
        weights[knot] = WEIGHT_GRID[np.abs(mixed - targets[known, knot, None]).mean(axis=0).argmin()]
    return weights


def blended(nb: dict, chosen: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The blend of every cutoff with weights fitted without its match on the in-play cutoffs, and the weights of
    every fold (matches, 40)."""
    matches, in_play = nb["cutoffs"]["match"].to_numpy(), nb["cutoffs"]["in play"].to_numpy()
    forecast, fold_weights = chosen.copy(), []
    for match in nb["MATCHES"]:
        weights = blend_weights(chosen, candidate, nb["targets"], in_play & (matches != match))
        test = matches == match
        forecast[test] = (1 - weights) * chosen[test] + weights * candidate[test]
        fold_weights.append(weights)
    return forecast, np.array(fold_weights)


def own_errors(nb: dict, chosen: np.ndarray, candidate: np.ndarray) -> dict:
    """The candidate's mean absolute error (pp) at the knots of each group over the in-play cutoffs, and the
    correlation of its errors with the chosen model's over 11-40 s."""
    in_play = nb["cutoffs"]["in play"].to_numpy()
    error, chosen_error = candidate - nb["targets"], chosen - nb["targets"]
    row = {f"alone {group}": 100 * np.nanmean(np.abs(error[in_play, knots])) for group, knots in GROUPS.items()}
    later = slice(FIRST_KNOTS, None)
    both = np.isfinite(error[in_play, later]) & np.isfinite(chosen_error[in_play, later])
    row["error correlation"] = np.corrcoef(error[in_play, later][both], chosen_error[in_play, later][both])[0, 1]
    return row


def band_scores(nb: dict, name: str, forecast: np.ndarray) -> pd.DataFrame:
    """The spec's band errors of `forecast` (cutoffs, 40) at every cutoff, one row per cutoff."""
    rows = []
    for match in nb["MATCHES"]:
        test = np.flatnonzero(nb["cutoffs"]["match"] == match)
        rows += nb["scored"](name, forecast[test], nb["cutoffs"].iloc[test])
    return pd.DataFrame(rows)


def main() -> None:
    nb = harness.load()
    chosen = chosen_held_out(nb)
    print("cached base models:", list(nb["forecasts"]), flush=True)
    candidates = {name: held_out(nb["forecasts"][name], nb) for name in CACHED if name in nb["forecasts"]}
    candidates["hold"] = np.zeros_like(chosen)
    candidates["hold at 10 s"] = np.repeat(chosen[:, FIRST_KNOTS - 1 : FIRST_KNOTS], 40, axis=1)
    if GRAPH_B.exists():
        candidates["graph B"] = held_out(load_graph_b(GRAPH_B), nb)
    candidates |= spot_forecasts(nb)
    print("candidates ready", flush=True)

    scores, own, weights = [band_scores(nb, "chosen", chosen)], {}, {}
    for name, candidate in candidates.items():
        forecast, fold_weights = blended(nb, chosen, candidate)
        scores.append(band_scores(nb, f"chosen + {name}", forecast))
        own[name] = own_errors(nb, chosen, candidate)
        weights[name] = fold_weights.mean(axis=0)[[10, 14, 19, 29, 39]]
    scores = pd.concat(scores)
    table = nb["pooled"](scores)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), "chosen")
    own = pd.DataFrame(own).T
    weights = pd.DataFrame(weights, index=["11 s", "15 s", "20 s", "30 s", "40 s"]).T
    table.to_csv(DATA / "screen.csv", index=False)
    own.to_csv(DATA / "own_errors.csv")
    weights.to_csv(DATA / "blend_weights.csv")
    worse.to_csv(DATA / "matches_worse.csv")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(own.round(3).to_string())
    print(weights.round(2).to_string())
    print(worse.to_string())


if __name__ == "__main__":
    main()
