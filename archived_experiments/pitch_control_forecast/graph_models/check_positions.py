"""Check: option A with no correction (the LQR's changes) must give the 1e-4 LQR's cached forecasts."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import base_graph
import dataset
import harness

nb = harness.load()
data = dataset.build(nb["halves"], nb["cutoffs"])
match = nb["MATCHES"][1]
scored = nb["cutoffs"][nb["cutoffs"]["match"] == match]
rows = base_graph.rows_of(data, scored)
knots = (
    base_graph.control_of_positions(nb, data, rows, data["lqr_change"][rows])
    - scored["current control"].to_numpy()[:, None]
)
with np.load("experiments/stacking/base_LQR_0.0001.npz", allow_pickle=False) as saved:
    cached = saved[f"{match}__{match}"][:, :10]
print("max difference (pp):", 100 * np.nanmax(np.abs(knots - cached)), "rows", len(rows))
difference = 100 * np.abs(knots - cached)
print("mean (pp):", np.nanmean(difference), "rows above 0.01 pp:", (np.nanmax(difference, axis=1) > 0.01).sum())
worst = int(np.nanargmax(np.nanmax(difference, axis=1)))
row = rows[worst]
print("worst cutoff", scored.iloc[worst][["half", "cutoff"]].to_dict(), "tracked", data["mask"][row].sum())
from pitch_control_forecast.fields import history
from pitch_control_forecast import lqr

past = history(nb["halves"][match, scored.iloc[worst]["half"]], scored.iloc[worst]["cutoff"])
target, state, now = lqr.player_state(past)
print("players with NaN state but tracked now:", np.flatnonzero(np.isnan(state[:, 0, 0]) & np.isfinite(now[:, 0])))
