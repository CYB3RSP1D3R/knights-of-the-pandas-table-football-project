"""The forecast pipeline (pipelines/forecast.py) with only the two stacked models, written to
experiments/graph_stack_pipeline/ instead of to outputs/ and pitch_control_forecast/weights/, to compare them on the
pipeline's own leave-one-match-out cutoffs.

Run: python archived_experiments/pitch_control_forecast/graph_stack_pipeline/run.py"""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import argparse

from pipelines import forecast
from archived_experiments.pitch_control_forecast.models import stack_then_ridge
from pitch_control_forecast import graph_stack

OUT = Path("experiments") / "graph_stack_pipeline"  # the outputs stay there

forecast.MODELS = {
    "stack, then second-stage ridge with positions": stack_then_ridge.ControlModel,
    "graph stack, then second-stage ridge, graph B blended in": graph_stack.ControlModel,
}
parser = argparse.ArgumentParser()
forecast.add_arguments(parser)
forecast.run(parser.parse_args(["--out", str(OUT), "--weights", str(OUT / "weights")]))
