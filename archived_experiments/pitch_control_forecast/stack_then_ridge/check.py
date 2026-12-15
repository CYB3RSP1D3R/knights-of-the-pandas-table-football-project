"""Fit stack_then_ridge without the public match, score it on that match's held-out cutoffs and the public windows,
then fit it on every match and save its weights to archived_experiments/pitch_control_forecast/models/weights/."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from time import perf_counter

import numpy as np
import pandas as pd

from data_loading.util import DATA_FOLDER, match_ids
from pipelines import forecast
from archived_experiments.pitch_control_forecast.models import stack_then_ridge
from pitch_control_forecast.fields import FORECAST_FRAMES, history, training_cutoffs

OUT = Path("experiments") / "stack_then_ridge"
WEIGHTS = Path("archived_experiments") / "pitch_control_forecast" / "models" / "weights"
PUBLIC = "DFL-MAT-J03WMX"

halves = {}
for match in match_ids(DATA_FOLDER):
    for half, fields in forecast.match_fields(match).items():
        halves[match, half] = fields

started = perf_counter()
model = stack_then_ridge.ControlModel().fit([fields for (match, _), fields in halves.items() if match != PUBLIC])
print(f"fitted without {PUBLIC}: {perf_counter() - started:.0f} s", flush=True)
print("stack weights (rows 1-10 s; hold, LQR, ridge, trees, LQR slow):")
print(np.round(model.stack_weights, 2), flush=True)

rows = []
started = perf_counter()
for (match, half), fields in halves.items():
    if match != PUBLIC:
        continue
    sets = {"in play": training_cutoffs(fields, 5), "uninterrupted": forecast.uninterrupted_cutoffs(fields, 5)}
    for cutoff in np.union1d(*sets.values()):
        actual = fields["control"][cutoff + 1 : cutoff + 1 + FORECAST_FRAMES]
        row = {cutoff_set: cutoff in cutoffs for cutoff_set, cutoffs in sets.items()}
        rows.append(row | forecast.band_errors(model.predict(history(fields, cutoff)), actual))
errors = pd.DataFrame(rows)
print(
    f"{len(errors)} held-out cutoffs: {perf_counter() - started:.0f} s ({1000 * (perf_counter() - started) / len(errors):.0f} ms each)"
)
held_out = pd.DataFrame(
    {cutoff_set: errors[errors[cutoff_set]][list(forecast.BANDS)].mean() for cutoff_set in forecast.CUTOFF_SETS}
).T
held_out.to_csv(OUT / "held_out_J03WMX.csv")
print(held_out.round(2), flush=True)

forecast.trained_forecasters = lambda training: {"hold": forecast.hold, "stack, then ridge": model.predict}
windows = forecast.public_windows(Path("..") / "public_data", halves)
windows.to_csv(OUT / "public_windows.csv", index=False)
print(windows.round(2), flush=True)

started = perf_counter()
stack_then_ridge.ControlModel().fit(list(halves.values())).save(WEIGHTS)
print(f"fitted on all {len(halves)} halves and saved to {WEIGHTS}: {perf_counter() - started:.0f} s")
