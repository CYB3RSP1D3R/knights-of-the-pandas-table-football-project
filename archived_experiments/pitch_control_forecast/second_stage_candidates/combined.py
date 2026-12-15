"""The best first stage (the stack of five + graph A + graph B + ridge with C features) with the chosen second stage,
then with graph B blended into the second stage as in screen.py. Compared with the chosen model on the same held-out
cutoffs. Writes combined.csv and combined_matches_worse.csv here."""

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
DATA = Path("experiments") / "second_stage_candidates"  # the data and outputs stay there
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import c_features  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402

NEW_PARTS = ["ridge + C", "graph A", "graph B"]


def two_stage_held_out(nb: dict, names: list[str]) -> np.ndarray:
    """(cutoffs, 40) the forecast change of every cutoff by the per-horizon stack of `names` on 1-10 s, then the
    chosen second-stage ridge, each cutoff from the fold that holds out its match."""
    forecast = np.full(nb["targets"].shape, np.nan)
    for test_match in nb["MATCHES"]:
        stacked = nb["stack_forecasts"](test_match, names, nb["PerHorizonWeights"], nb["FIRST_KNOTS"])
        inputs = nb["second_stage_inputs"](stacked)
        extra = nb["chosen_extra"](inputs, test_match, "linear, all features", False)
        joined = nb["joined"](inputs, nb["second_stage_changes"](inputs, extra))
        forecast[inputs["positions"][inputs["test"]]] = joined[inputs["test"]]
    return forecast


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    nb["forecasts"]["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        nb["forecasts"][f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))
    graph_b = screen.held_out(nb["forecasts"]["graph B"], nb)

    first_stages = {"chosen": nb["PRUNED"], "stack + A + B + ridge with C": [*nb["PRUNED"], *NEW_PARTS]}
    scores, weights = [], {}
    for label, names in first_stages.items():
        forecast = two_stage_held_out(nb, names)
        scores.append(screen.band_scores(nb, label, forecast))
        with_b, fold_weights = screen.blended(nb, forecast, graph_b)
        scores.append(screen.band_scores(nb, f"{label}, then B blended in at 11-40 s", with_b))
        weights[label] = fold_weights.mean(axis=0)[[10, 14, 19, 29, 39]]
        print(f"{label}: done", flush=True)
    scores = pd.concat(scores)
    table = nb["pooled"](scores)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), "chosen")
    table.to_csv(DATA / "combined.csv", index=False)
    worse.to_csv(DATA / "combined_matches_worse.csv")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(worse.to_string())
    print(pd.DataFrame(weights, index=["11 s", "15 s", "20 s", "30 s", "40 s"]).T.round(2).to_string())


if __name__ == "__main__":
    main()
