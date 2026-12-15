"""Score the graph options against the chosen model ("stack, then ridge"), the notebook's way: leave one match out,
the stack and the second stage fitted on out-of-fold forecasts, band errors over the in-play and uninterrupted
cutoffs. Writes band_errors.csv and matches_worse.csv here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import base_graph
import c_features
import dataset
import harness
from pitch_control_forecast import ridge

OUT = Path("experiments") / "graph_models"
B_DEPTHS = np.arange(10, 41, 5)  # option B's forecast change at these depths goes to the second stage


def load_forecasts(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        return {(tuple(key.split("__")[0].split("+")), key.split("__")[1]): saved[key] for key in saved.files}


def ridge_forecasts(nb: dict, data: dict, features: np.ndarray, rows: np.ndarray) -> dict:
    """Out-of-fold forecasts (LEFT_OUT format) of a ridge on `features` (data rows) fitted every second of play."""
    forecasts = {}
    known = data["trained"] & np.isfinite(data["control_targets"]).all(axis=1)
    for left_out in nb["LEFT_OUT"]:
        learn = known & ~np.isin(data["match"], left_out)
        model = ridge.ControlModel().fit_rows(features[learn], data["control_targets"][learn])
        for match in left_out:
            chosen = rows[(nb["cutoffs"]["match"] == match).to_numpy()]
            forecasts[left_out, match] = model.design(features[chosen]) @ model.coefficients
    return forecasts


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])  # the data's row of every scored cutoff
    c_all = c_features.build(nb["halves"], data)
    forecasts = nb["forecasts"]
    control_columns = data["graph"][:, 1:]  # CONTROL_FEATURES
    forecasts["ridge (rebuilt)"] = ridge_forecasts(nb, data, control_columns, rows)
    forecasts["ridge + C"] = ridge_forecasts(nb, data, np.hstack([control_columns, c_all]), rows)
    graph_models = [name for name in ("A", "B") if base_graph.forecast_path(name).exists()]
    for name in graph_models:
        forecasts[f"graph {name}"] = load_forecasts(base_graph.forecast_path(name))

    cutoffs, matches = nb["cutoffs"], nb["MATCHES"]
    pruned, chosen_name = nb["PRUNED"], nb["CHOSEN"]
    stacks = {"stack of five (chosen)": pruned, "+ ridge + C": [*pruned, "ridge + C"]}
    stacks |= {f"+ graph {name}": [*pruned, f"graph {name}"] for name in graph_models}
    if graph_models:
        stacks["+ all new"] = [*pruned, "ridge + C", *(f"graph {name}" for name in graph_models)]

    scores = []
    for test_match in matches:
        test_rows = cutoffs.iloc[np.flatnonzero(cutoffs["match"] == test_match)]
        for name in ["LQR", "ridge", "ridge (rebuilt)", "ridge + C", *(f"graph {m}" for m in graph_models)]:
            scores += nb["scored"](f"alone: {name}", forecasts[name][(test_match,), test_match], test_rows)
        for stack_name, names in stacks.items():
            stacked = nb["stack_forecasts"](test_match, names, nb["PerHorizonWeights"], nb["FIRST_KNOTS"])
            inputs = nb["second_stage_inputs"](stacked)
            positions = inputs["positions"]
            chosen_extra = nb["chosen_extra"](inputs, test_match, "linear, all features", False)
            extras = {"": chosen_extra, ", + C in second stage": np.hstack([chosen_extra, c_all[rows[positions]]])}
            if "B" in graph_models:
                train_rows, train_b, test_rows_b, test_b = nb["fold_changes"](test_match, ["graph B"])
                assert (np.r_[train_rows, test_rows_b] == positions).all()
                b_later = np.concatenate([train_b, test_b])[:, 0, B_DEPTHS - 1]
                extras[", + B in second stage"] = np.hstack([chosen_extra, b_later])
                extras[", + B and C in second stage"] = np.hstack([chosen_extra, b_later, c_all[rows[positions]]])
                b_direct = np.hstack([inputs["first stage"], np.concatenate([train_b, test_b])[:, 0, 10:]])
                scores += nb["scored_test"](f"{stack_name}, then graph B for 10-40 s", inputs, b_direct)
            for extra_name, extra in extras.items():
                forecast = nb["joined"](inputs, nb["second_stage_changes"](inputs, extra))
                label = (
                    chosen_name if stack_name.endswith("(chosen)") and extra_name == "" else f"{stack_name}{extra_name}"
                )
                scores += nb["scored_test"](label, inputs, forecast)
        print(f"held out {test_match}", flush=True)
    scores = pd.DataFrame(scores)
    table = nb["pooled"](scores)
    table.to_csv(OUT / "band_errors.csv", index=False)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), chosen_name)
    worse.to_csv(OUT / "matches_worse.csv")
    pd.set_option("display.width", 200)
    print(table[table["cutoffs"] == "in play"].round(3).to_string(index=False))
    print(table[table["cutoffs"] == "uninterrupted"].round(3).to_string(index=False))
    print(worse.loc["in play"].to_string())


if __name__ == "__main__":
    main()
