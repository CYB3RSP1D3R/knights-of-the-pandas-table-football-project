"""Model selection for the first stage of eight (the stack of five + ridge with C + graph A + graph B), as
control_stacking.ipynb did for its eight: the per-horizon weights refitted without one model at a time, then the
chosen second stage, scored on the same held-out cutoffs. Also the four models that kept weight (slow LQR, ridge with
C, graph A, graph B) alone. Writes drop_one.csv (band errors), drop_one_growth.csv (how much each band's error grows
when a model is dropped, pp; positive means it helps) and drop_one_matches.csv (in how many held-out matches it grows)."""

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
import combined  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402

ALL_EIGHT = "all eight"
KEPT_FOUR = ["LQR slow", "ridge + C", "graph A", "graph B"]


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    nb["forecasts"]["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        nb["forecasts"][f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))
    eight = [*nb["PRUNED"], "ridge + C", "graph A", "graph B"]
    stacks = {"chosen (five)": nb["PRUNED"], ALL_EIGHT: eight}
    stacks |= {f"without {name}": [other for other in eight if other != name] for name in eight}
    stacks["the four that kept weight"] = KEPT_FOUR

    scores = []
    for label, names in stacks.items():
        scores.append(screen.band_scores(nb, label, combined.two_stage_held_out(nb, names)))
        print(f"{label}: done", flush=True)
    scores = pd.concat(scores)
    table = nb["pooled"](scores)
    bands = [column for column in table.columns if column.endswith(" s")]
    reference = table[table["model"] == ALL_EIGHT].set_index("cutoffs")[bands]
    growth = table.set_index(["cutoffs", "model"])[bands] - reference
    matches = nb["matches_hurt"](nb["by_match_of"](scores), ALL_EIGHT)
    table.to_csv(DATA / "drop_one.csv", index=False)
    growth.to_csv(DATA / "drop_one_growth.csv")
    matches.to_csv(DATA / "drop_one_matches.csv")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(growth.loc["in play"].round(3).to_string())
    print(matches.loc["in play"].to_string())


if __name__ == "__main__":
    main()
