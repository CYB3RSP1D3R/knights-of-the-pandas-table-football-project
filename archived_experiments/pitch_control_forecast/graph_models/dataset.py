"""The graphs of every half at its training cutoffs (every second, in play) and at the scored cutoffs of the notebook,
with the tracked nodes first so that a batch needs only as many node slots as its fullest graph; cached."""

from pathlib import Path

import numpy as np

from graph_data import half_graphs
from pitch_control_forecast.fields import training_cutoffs

CACHE = Path("experiments") / "graph_models" / "cache" / "graphs.npz"
STACKED = ("nodes", "mask", "graph", "lqr_change", "position_targets", "control_targets", "slots")
PER_ROW = ("match", "half", "cutoff", "direction", "current")


def compacted(graphs: dict) -> dict:
    """The graphs with the tracked nodes first (the ball's node is the last of the original order), the players'
    changes of position in the same slots, and `slots`: each slot's original node (-1 for none)."""
    order = np.argsort(~graphs["mask"], axis=1, kind="stable")
    rows = np.arange(len(order))[:, None]
    players = graphs["lqr_change"].shape[1]
    ball_change = np.zeros_like(graphs["lqr_change"][:, :1])
    lqr_change = np.concatenate([graphs["lqr_change"], ball_change], axis=1)
    targets = np.concatenate([graphs["position_targets"], np.full_like(ball_change, np.nan)], axis=1)
    targets[:, players] = np.nan  # the ball's node has no position target
    mask = graphs["mask"][rows, order]
    return {
        "nodes": graphs["nodes"][rows, order],
        "mask": mask,
        "graph": graphs["graph"],
        "lqr_change": lqr_change[rows, order],
        "position_targets": targets[rows, order],
        "control_targets": graphs["control_targets"],
        "slots": np.where(mask, order, -1),
    }


def padded(value: np.ndarray, slots: int, fill) -> np.ndarray:
    """`value` (rows, nodes, ...) with as many node slots as `slots`, the new ones `fill`."""
    extra = np.full((value.shape[0], slots - value.shape[1], *value.shape[2:]), fill, dtype=value.dtype)
    return np.concatenate([value, extra], axis=1)


def build(halves: dict, scored: "pd.DataFrame") -> dict:
    """The graphs of every half of `halves` ({(match, half): fields}) at its training cutoffs every second and its
    cutoffs in `scored` (the notebook's cutoffs table), with `trained` True at the training cutoffs; read from CACHE
    if built before."""
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}
    parts = []
    for (match, half), fields in halves.items():
        trained = training_cutoffs(fields, 1)
        chosen = scored[(scored["match"] == match) & (scored["half"] == half)]["cutoff"].to_numpy()
        cutoffs = np.union1d(trained, chosen)
        graphs = half_graphs(fields, cutoffs)
        part = compacted(graphs)
        part |= {"match": np.full(len(cutoffs), match), "half": np.full(len(cutoffs), half), "cutoff": cutoffs}
        part |= {"direction": graphs["direction"], "current": graphs["current"], "trained": np.isin(cutoffs, trained)}
        part["slots_used"] = part["mask"].sum(1).max()
        parts.append(part)
    slots = max(part["slots_used"] for part in parts)
    data = {}
    for name in STACKED:
        fill = {"mask": False, "slots": -1, "position_targets": np.nan}.get(name, 0)
        if name in ("graph", "control_targets"):
            data[name] = np.concatenate([part[name] for part in parts])
        else:
            data[name] = np.concatenate([padded(part[name][:, :slots], slots, fill) for part in parts])
    for name in (*PER_ROW, "trained"):
        data[name] = np.concatenate([part[name] for part in parts])
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **data)
    return data
