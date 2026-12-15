"""Build the graph dataset and time one epoch of each option."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import harness

nb = harness.load()
import dataset
import networks

started = perf_counter()
data = dataset.build(nb["halves"], nb["cutoffs"])
print(f"dataset: {perf_counter() - started:.0f} s", {k: v.shape for k, v in data.items()}, flush=True)
print("trained rows", data["trained"].sum(), "slots", data["mask"].shape[1], "max tracked", data["mask"].sum(1).max())
torch.set_num_threads(8)
rows = np.flatnonzero(data["trained"])[:2560]
for kind in ("A", "B"):
    networks.MAX_EPOCHS = 1
    started = perf_counter()
    model = networks.train(kind, data, rows, rows[:256])
    print(kind, f"{perf_counter() - started:.1f} s per 2,560 rows", "loss", round(model.best_loss, 3), flush=True)
