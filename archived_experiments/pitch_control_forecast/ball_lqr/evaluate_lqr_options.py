"""Score the LQR options with the ball in the state (option 1: ball_state_lqr.py; option 2: joint_lqr.py, if run) as
graph A was scored: alone, and as base models of the first stage followed by the chosen second stage, against the
chosen model, the stack with graph A, and with A, B and ridge + C. Writes options_band_errors.csv,
options_matches_worse.csv and options_first_stage_weights.csv here."""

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
sys.path.insert(0, str(HERE.parent / "second_stage_candidates"))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import c_features  # noqa: E402
import combined  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402

OPTIONS = {
    "LQR with ball (option 1)": DATA / "base_ball_state_lqr.npz",
    "joint LQR with ball and marking (option 2)": DATA / "base_joint_lqr.npz",
}
SHOWN_S = [1, 3, 5, 10]


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    forecasts = nb["forecasts"]
    forecasts["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        forecasts[f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))
    forecasts["ball LQR (b) linear correction"] = evaluate.load_forecasts(DATA / "base_ball_lqr_b.npz")
    options = [name for name, path in OPTIONS.items() if path.exists()]
    for name in options:
        forecasts[name] = evaluate.load_forecasts(OPTIONS[name])

    scores = []
    for name in ["LQR", "ball LQR (b) linear correction", *options, "graph A"]:
        scores.append(screen.band_scores(nb, f"alone: {name}", screen.held_out(forecasts[name], nb)))
    five = nb["PRUNED"]
    first_stages = {"chosen": five, **{f"stack + {name}": [*five, name] for name in options}}
    first_stages["stack + graph A"] = [*five, "graph A"]
    first_stages["stack + A + B + ridge with C"] = [*five, "graph A", "graph B", "ridge + C"]
    first_stages |= {f"stack + {name} + B + ridge with C": [*five, name, "graph B", "ridge + C"] for name in options}
    weights = []
    for label, names in first_stages.items():
        scores.append(screen.band_scores(nb, label, combined.two_stage_held_out(nb, names)))
        if any(name in label for name in options):
            fold_weights = [
                nb["stack_forecasts"](m, names, nb["PerHorizonWeights"], nb["FIRST_KNOTS"])["weights"]
                for m in nb["MATCHES"]
            ]
            table = pd.DataFrame(
                np.mean(fold_weights, axis=0), index=pd.Index(np.arange(1, 11), name="depth (s)"), columns=names
            )
            weights.append(table.loc[SHOWN_S].assign(stack=label).set_index("stack", append=True).swaplevel())
        print(f"{label}: done", flush=True)
    scores = pd.concat(scores)
    table = nb["pooled"](scores)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), "chosen")
    weights = pd.concat(weights)
    table.to_csv(DATA / "options_band_errors.csv", index=False)
    worse.to_csv(DATA / "options_matches_worse.csv")
    weights.to_csv(DATA / "options_first_stage_weights.csv")
    pd.set_option("display.width", 240)
    print(table.round(3).to_string(index=False))
    print(worse.loc["in play"].to_string())
    print(weights.round(2).to_string())


if __name__ == "__main__":
    main()
