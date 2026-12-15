"""Screen second-stage candidate 4 (graph B with a tactical memory, memory_graph.py) on the base of screen_1_2.py:
plain graph B trained again with seed 1, then graph B with the memory with seeds 0 and 1, each held out by match.
Writes screen_4.csv and its companions and the held-out forecasts into forecasts.npz here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "second_stage_candidates"))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import dataset  # noqa: E402
import harness  # noqa: E402
import memory_graph  # noqa: E402
import screen_1_2  # noqa: E402


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    with np.load(screen_1_2.FORECASTS, allow_pickle=False) as saved:
        forecasts = {name: saved[name] for name in saved.files}
    found = {"graph B, seed 1": memory_graph.held_out(nb, data, base_graph.rows_of, seed=1)}
    print("plain graph B, seed 1: done", flush=True)
    remembered = memory_graph.with_memory(data, memory_graph.memory_table(nb["halves"], data))
    for seed in (0, 1):
        found[f"graph B + memory, seed {seed}"] = memory_graph.held_out(nb, remembered, base_graph.rows_of, seed)
        print(f"graph B + memory, seed {seed}: done", flush=True)
    found["graph B, 2 seeds"] = (forecasts["graph B"] + found["graph B, seed 1"]) / 2
    found["graph B + memory, 2 seeds"] = (found["graph B + memory, seed 0"] + found["graph B + memory, seed 1"]) / 2
    forecasts |= found
    np.savez(screen_1_2.FORECASTS, **forecasts)
    screen_1_2.report(nb, forecasts, found, "4")


if __name__ == "__main__":
    main()
