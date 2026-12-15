"""Out-of-fold forecasts of a graph option (A or B), in the notebook's format: for every set of left-out matches
(LEFT_OUT: each match, and each pair), the change of the home control 1-40 s after each of their scored cutoffs from a
network trained without them.
Run: python archived_experiments/pitch_control_forecast/graph_models/base_graph.py A (or B)."""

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
import torch

sys.path.insert(0, str(Path(__file__).parent))
import dataset
import harness
import networks
from graph_data import POSITION_KNOTS_S, half_graphs
from pitch_control_forecast.fields import home_control

OUT = Path("experiments") / "graph_models"


def forecast_path(kind: str) -> Path:
    return OUT / f"base_graph_{kind}.npz"


def rows_of(data: dict, scored: pd.DataFrame) -> np.ndarray:
    """The data's row of every cutoff of `scored`, in its order."""
    index = {key: row for row, key in enumerate(zip(data["match"], data["half"], data["cutoff"]))}
    return np.array([index[key] for key in zip(scored["match"], scored["half"], scored["cutoff"])])


def control_of_positions(nb: dict, data: dict, rows: np.ndarray, changes: np.ndarray) -> np.ndarray:
    """(rows, POSITION_KNOTS_S) the home Voronoi control of the players moved by `changes` (rows, slots, knots, 2,
    turned) from where they start at each row's cutoff; players not tracked at the cutoff stay off the pitch."""
    controls = np.empty((len(rows), len(POSITION_KNOTS_S)))
    keys = list(zip(data["match"][rows], data["half"][rows]))
    for match, half in dict.fromkeys(keys):
        chosen = np.flatnonzero([key == (match, half) for key in keys])
        fields = nb["halves"][match, half]
        graphs = half_graphs(fields, data["cutoff"][rows[chosen]])
        players = graphs["start"].shape[1]
        moved = np.full((len(chosen), len(POSITION_KNOTS_S), players, 2), np.nan)
        for position, row in enumerate(rows[chosen]):
            slots = data["slots"][row]
            tracked = (slots >= 0) & (slots < players)
            turned_back = changes[chosen[position]][tracked] * data["direction"][row]  # a half turn is its own inverse
            moved[position][:, slots[tracked]] = np.moveaxis(
                graphs["start"][position, slots[tracked]][:, None] + turned_back, 0, 1
            )
        home = graphs["home_players"]
        flat = moved.reshape(-1, players, 2)
        controls[chosen] = home_control(flat[:, :home], flat[:, home:], fields["pitch_bounds"]).reshape(len(chosen), -1)
    return controls


def run(kind: str) -> None:
    torch.set_num_threads(4)
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    cutoffs, matches = nb["cutoffs"], nb["MATCHES"]
    forecasts, log = {}, []
    for left_out in nb["LEFT_OUT"]:
        started = perf_counter()
        kept = [match for match in matches if match not in left_out]
        validation = (data["match"] == kept[-1]) & (data["half"] == "secondHalf")
        training = np.flatnonzero(data["trained"] & ~np.isin(data["match"], left_out) & ~validation)
        model = networks.train(kind, data, training, np.flatnonzero(validation))
        for match in left_out:
            scored = cutoffs[cutoffs["match"] == match]
            rows = rows_of(data, scored)
            output = networks.forecast(kind, model, data, rows)
            if kind == "A":
                knots = control_of_positions(nb, data, rows, output) - scored["current control"].to_numpy()[:, None]
                change = np.hstack([knots, np.repeat(knots[:, -1:], 40 - knots.shape[1], axis=1)])  # held after 10 s
            else:
                change = output
            forecasts[left_out, match] = change
        log.append(
            {"left out": "+".join(left_out), "validation loss": model.best_loss, "seconds": perf_counter() - started}
        )
        print(log[-1], flush=True)
    np.savez(
        forecast_path(kind),
        **{f"{'+'.join(left_out)}__{match}": value for (left_out, match), value in forecasts.items()},
    )
    pd.DataFrame(log).to_csv(OUT / f"training_log_{kind}.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
