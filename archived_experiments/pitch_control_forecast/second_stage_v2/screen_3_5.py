"""Screen second-stage candidates 3 (phase of play, phase_of_play.py) and 5 (game state, game_state.py), each alone
and together, on the base of screen_1_2.py, as that script screens candidates 1 and 2. Writes screen_3_5.csv and its
companions, choices_3_5.csv and the candidates' held-out forecasts into forecasts.npz here."""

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
import dataset  # noqa: E402
import game_state  # noqa: E402
import harness  # noqa: E402
import phase_of_play  # noqa: E402
import screen_1_2  # noqa: E402

FEATURE_CACHE = {"phase": DATA / "phase_features.npy", "game state": DATA / "game_state_features.npy"}
BUILDERS = {"phase": phase_of_play.feature_table, "game state": game_state.feature_table}


def features(nb: dict, data: dict, name: str) -> np.ndarray:
    """The feature table `name` at every row of the graph data, cached in FEATURE_CACHE."""
    if FEATURE_CACHE[name].exists():
        return np.load(FEATURE_CACHE[name])
    table = BUILDERS[name](nb["halves"], data)
    np.save(FEATURE_CACHE[name], table)
    return table


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    with np.load(screen_1_2.FORECASTS, allow_pickle=False) as saved:
        forecasts = {name: saved[name] for name in saved.files}
    tables = {name: features(nb, data, name) for name in FEATURE_CACHE}
    tables["phase + game state"] = np.hstack([tables["phase"], tables["game state"]])
    print("features ready", flush=True)
    rows = base_graph.rows_of(data, nb["cutoffs"])
    found, choices = {}, []
    for label, table in tables.items():
        made, alphas = phase_of_play.held_out(nb, data, table, rows, label)
        found |= made
        choices += [choice | {"features": label} for choice in alphas]
    forecasts |= found
    np.savez(screen_1_2.FORECASTS, **forecasts)
    pd.DataFrame(choices).to_csv(DATA / "choices_3_5.csv", index=False)
    print(pd.DataFrame(choices).to_string(index=False))
    screen_1_2.report(nb, forecasts, found, "3_5")


if __name__ == "__main__":
    main()
