"""Rescore the chosen model (the stack of five, then the second-stage ridge), the four (slow LQR, ridge with C, graph A,
graph B, then the same second stage) and the four with graph B blended in at 11-40 s, with the possession forecasts
of the current possession weights. The stacking notebook's cache of them (experiments/stacking/possession_first_10_s.npy)
must be moved away first so that harness.load() rebuilds it. Writes rescore.csv, rescore_matches_worse.csv and
rescore_forecasts.npz here, and how much the possession forecasts changed (possession_change.csv)."""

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
DATA = Path("experiments") / "second_stage_v2"  # the data and outputs stay there
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "second_stage_candidates"))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import c_features  # noqa: E402
import combined  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402

STACKING = Path("experiments") / "stacking"
OLD_POSSESSION = STACKING / "possession_first_10_s_old_weights.npy"
THE_FOUR = ["LQR slow", "ridge + C", "graph A", "graph B"]
CHOSEN, FOUR, FOUR_B = "chosen (five)", "the four", "the four, B blended in"


def possession_change(nb: dict) -> pd.DataFrame:
    """The share of forecast frames whose possession label changed with the new weights, per match."""
    old, new = np.load(OLD_POSSESSION), nb["possession_ahead"]
    changed = (old != new).mean(axis=1)
    return pd.DataFrame({"match": nb["cutoffs"]["match"], "changed share": changed}).groupby("match").mean()


def main() -> None:
    nb = harness.load()
    print(possession_change(nb).round(4).to_string(), flush=True)
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    nb["forecasts"]["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        nb["forecasts"][f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))

    forecasts = {CHOSEN: screen.chosen_held_out(nb), FOUR: combined.two_stage_held_out(nb, THE_FOUR)}
    forecasts[FOUR_B], fold_weights = screen.blended(
        nb, forecasts[FOUR], screen.held_out(nb["forecasts"]["graph B"], nb)
    )
    np.savez(DATA / "rescore_forecasts.npz", **forecasts)
    scores = pd.concat([screen.band_scores(nb, name, forecast) for name, forecast in forecasts.items()])
    table = nb["pooled"](scores)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), CHOSEN)
    table.to_csv(DATA / "rescore.csv", index=False)
    worse.to_csv(DATA / "rescore_matches_worse.csv")
    possession_change(nb).to_csv(DATA / "possession_change.csv")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(worse.to_string())
    weights = pd.Series(fold_weights.mean(axis=0)[[10, 14, 19, 29, 39]], index=["11 s", "15 s", "20 s", "30 s", "40 s"])
    print("graph B's blend weight:", weights.round(2).to_dict())


if __name__ == "__main__":
    main()
