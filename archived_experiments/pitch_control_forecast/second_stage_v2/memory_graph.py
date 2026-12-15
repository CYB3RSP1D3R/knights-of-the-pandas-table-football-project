"""Candidate 4: graph B with a tactical memory. Every player's node gets seven more features: the offset from their
mean position over the last MEMORY_S (x, y), their spread there (sd of x, of y), and the offset from their spot in
the current situation (their mean position over the half so far while the team now in possession had the ball; x, y,
and whether there were SITUATION_MIN_S such seconds). Trained as graph B (experiments/graph_models), on the folds that
leave one match out. Plain graph B is trained again with another seed to show how much a seed alone moves it."""

import sys
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
DATA = Path("experiments") / "second_stage_v2"  # the data and outputs stay there
sys.path.insert(0, str(HERE.parent / "graph_models"))
import networks  # noqa: E402
from graph_data import X_COLUMNS, Y_COLUMNS  # noqa: E402

from pitch_control_forecast.fields import FRAMERATE  # noqa: E402

MEMORY_S = 180
SITUATION_MIN_S = 60
MEMORY_FEATURES = ["recent offset x", "recent offset y", "recent sd x", "recent sd y"]
MEMORY_FEATURES += ["situation offset x", "situation offset y", "has situation spot"]
CACHE = DATA / "memory_features.npy"


def cumulative(samples: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Running totals over seconds, with a zero first row, of the positions (seconds, players, 2) where `keep`
    (seconds,) and tracked: their sum, sum of squares and count."""
    tracked = np.isfinite(samples) & keep[:, None, None]
    values = np.where(tracked, samples, 0.0)
    zero = np.zeros((1, *samples.shape[1:]))
    return tuple(np.concatenate([zero, np.cumsum(part, axis=0)]) for part in (values, values**2, tracked.astype(float)))


def half_memory(fields: dict, cutoffs: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """(cutoffs, players + 1, MEMORY_FEATURES) in the original node order (home, away, ball), turned by `direction`
    as the other node features; zeros for the ball and for players not tracked at the cutoff."""
    positions = np.concatenate([fields["home"], fields["away"]], axis=1)
    samples = positions[::FRAMERATE]
    seconds = cutoffs // FRAMERATE + 1  # running totals up to and including the cutoff's second
    now = positions[cutoffs]
    turn = direction[:, None, None]

    total, squares, count = cumulative(samples, np.ones(len(samples), bool))
    start = np.maximum(seconds - MEMORY_S, 0)
    recent_count = count[seconds] - count[start]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # no tracked seconds give NaN, set to 0 below
        recent_mean = (total[seconds] - total[start]) / recent_count
        recent_sd = np.sqrt(np.maximum((squares[seconds] - squares[start]) / recent_count - recent_mean**2, 0))

        possession = fields["possession"][::FRAMERATE]
        known = np.flatnonzero(fields["possession"] > 0)
        last_known = np.searchsorted(known, cutoffs, side="right") - 1  # the latest known flag at or before the cutoff
        current = np.where(last_known >= 0, fields["possession"][known[np.maximum(last_known, 0)]], 0)
        situation_mean = np.full_like(recent_mean, np.nan)
        for side in (1, 2):
            side_total, _, side_count = cumulative(samples, possession == side)
            enough = side_count[seconds] >= SITUATION_MIN_S
            mean = side_total[seconds] / side_count[seconds]
            chosen = (current == side)[:, None, None] & enough
            situation_mean = np.where(chosen, mean, situation_mean)

    players = np.stack(
        [
            *np.moveaxis((now - recent_mean) * turn / 20, -1, 0),  # scaled as graph_data's offset from usual
            *np.moveaxis(recent_sd / 10, -1, 0),
            *np.moveaxis((now - situation_mean) * turn / 20, -1, 0),
            np.isfinite(situation_mean[..., 0]).astype(float),
        ],
        axis=-1,
    )
    players = np.where(np.isfinite(now[..., :1]), np.nan_to_num(players), 0.0)
    ball = np.zeros((len(cutoffs), 1, len(MEMORY_FEATURES)))
    return np.concatenate([players, ball], axis=1)


def memory_table(halves: dict, data: dict) -> np.ndarray:
    """(rows, slots, MEMORY_FEATURES) at every row of the graph data, in its node slots; cached in CACHE."""
    if CACHE.exists():
        return np.load(CACHE)
    table = np.zeros((*data["slots"].shape, len(MEMORY_FEATURES)), dtype=np.float32)
    for match, half in dict.fromkeys(zip(data["match"], data["half"])):
        rows = np.flatnonzero((data["match"] == match) & (data["half"] == half))
        original = half_memory(halves[match, half], data["cutoff"][rows], data["direction"][rows])
        slots = data["slots"][rows]
        picked = np.take_along_axis(original, np.maximum(slots, 0)[..., None], axis=1)
        table[rows] = np.where((slots >= 0)[..., None], picked, 0.0)
    np.save(CACHE, table)
    return table


def with_memory(data: dict, table: np.ndarray) -> dict:
    """The graph data with the memory features after the node features, and networks told which of them turn with
    the pitch's symmetries."""
    first = data["nodes"].shape[2]
    networks.X_COLUMNS = X_COLUMNS + [first, first + 4]
    networks.Y_COLUMNS = Y_COLUMNS + [first + 1, first + 5]
    return data | {"nodes": np.concatenate([data["nodes"], table], axis=2)}


def held_out(nb: dict, data: dict, rows_of, seed: int) -> np.ndarray:
    """(cutoffs, 40) option B's held-out forecasts of `data`, one model per left-out match, trained as
    experiments/graph_models/base_graph.run trains it (validation: the second half of the last kept match)."""
    torch.set_num_threads(4)
    forecast = np.full(nb["targets"].shape, np.nan)
    matches = nb["MATCHES"]
    for match in matches:
        kept = [other for other in matches if other != match]
        validation = (data["match"] == kept[-1]) & (data["half"] == "secondHalf")
        training = np.flatnonzero(data["trained"] & (data["match"] != match) & ~validation)
        model = networks.train("B", data, training, np.flatnonzero(validation), seed=seed)
        test = np.flatnonzero(nb["cutoffs"]["match"] == match)
        forecast[test] = networks.forecast("B", model, data, rows_of(data, nb["cutoffs"].iloc[test]))
        print(f"held out {match}: validation loss {model.best_loss:.3f}", flush=True)
    return forecast
