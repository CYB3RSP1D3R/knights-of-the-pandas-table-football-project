"""Build option C's features for every row of the graph dataset (cached in cache/c_features.npy)."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(Path(__file__).parent))
import c_features
import dataset
import harness

nb = harness.load()
c_features.build(nb["halves"], dataset.build(nb["halves"], nb["cutoffs"]))
