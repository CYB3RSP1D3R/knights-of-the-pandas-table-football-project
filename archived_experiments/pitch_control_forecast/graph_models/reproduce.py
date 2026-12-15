"""Check the harness: rebuild the chosen model's out-of-fold scores and compare them with the notebook's CSV."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from time import perf_counter

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import harness

started = perf_counter()
nb = harness.load()
print(f"loaded in {perf_counter() - started:.0f} s; cutoffs {len(nb['cutoffs'])}", flush=True)
scores = []
for test_match in nb["MATCHES"]:
    inputs = nb["second_stage_inputs"](
        nb["stack_forecasts"](test_match, nb["PRUNED"], nb["PerHorizonWeights"], nb["FIRST_KNOTS"])
    )
    extra = nb["chosen_extra"](inputs, test_match, "linear, all features", False)
    forecast = nb["joined"](inputs, nb["second_stage_changes"](inputs, extra))
    scores += nb["scored_test"](nb["CHOSEN"], inputs, forecast)
    print(f"{test_match}: {perf_counter() - started:.0f} s", flush=True)
print(nb["pooled"](pd.DataFrame(scores)).round(3).to_string())
reference = pd.read_csv("experiments/stacking/absolute_error_and_context.csv")
print(reference[reference["model"] == nb["CHOSEN"]].round(3).to_string())
