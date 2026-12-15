"""The first stage's per-horizon weights over the stack of five and the stack with graph A, graph B and ridge with C
features, averaged over the six folds. Writes first_stage_weights.csv here."""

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
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import c_features  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402

SHOWN_S = [1, 2, 3, 5, 7, 10]


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    nb["forecasts"]["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        nb["forecasts"][f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))
    tables = []
    for label, names in {
        "chosen": nb["PRUNED"],
        "+ A, B, ridge + C": [*nb["PRUNED"], "ridge + C", "graph A", "graph B"],
    }.items():
        weights = np.mean(
            [
                nb["stack_forecasts"](m, names, nb["PerHorizonWeights"], nb["FIRST_KNOTS"])["weights"]
                for m in nb["MATCHES"]
            ],
            axis=0,
        )
        table = pd.DataFrame(weights, index=pd.Index(np.arange(1, 11), name="depth (s)"), columns=names)
        tables.append(table.loc[SHOWN_S].assign(stack=label).set_index("stack", append=True).swaplevel())
    table = pd.concat(tables)
    table.to_csv(DATA / "first_stage_weights.csv")
    pd.set_option("display.width", 220)
    print(table.round(2).fillna("").to_string())


if __name__ == "__main__":
    main()
