"""Training of the graph networks of graph_stack.py with torch (graph_network.py forecasts with numpy from the weights
trained here). Graph positions learns a correction of every player's LQR change of position at 1-10 s (Huber loss in
m), graph control the change of the home control at 1-40 s (absolute error in pp), both with random mirrors and swaps
of the pitch, stopped at the epoch with the lowest loss on a validation half. Not part of the submission.

The graphs of every training cutoff of a half and the trained networks are cached in CACHE, keyed by the halves'
contents, so that refitting on the same matches (as the pipeline's leave-one-match-out does) reuses them.

Acknowledgements: We used Claude Code to help write the training (half_rows, GraphNet, transformed, loss_of, train,
trained_network), and we validated the results by training the model and by running on the data data."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data_loading.util import duration, write_atomically
from pitch_control_forecast import tactical_features
from pitch_control_forecast.fields import FRAMERATE, history, training_cutoffs
from pitch_control_forecast.graph_features import (
    AWAY_COLUMN,
    CONTROL_KNOTS_S,
    GRAPH_SIGNS,
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    HOME_COLUMN,
    POSITION_KNOTS_S,
    X_COLUMNS,
    Y_COLUMNS,
    cutoff_graph,
    padded,
    tracked_only,
)

CACHE = Path("outputs") / "cache" / "graph_stack"
VERSION = "2"  # change when the graphs or the training change, so that the cache is not reused
HIDDEN = 64
ROUNDS = 2
BATCH = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 40
PATIENCE = 4  # epochs without a better validation loss before training stops
HUBER_M = 1.0
THREADS = 4
PER_ROW = ("graph", "control_targets", "tactical", "cutoff", "direction", "current", "home_players")
PER_NODE = {"nodes": 0.0, "mask": False, "lqr_change": 0.0, "slots": -1, "position_targets": np.nan, "start": np.nan}


def fingerprint(fields: dict) -> str:
    """A short hash of a half's positions and control, to key the cache."""
    digest = hashlib.sha1()
    for name in ("home", "away", "ball", "control"):
        digest.update(np.ascontiguousarray(fields[name]).tobytes())
    return digest.hexdigest()[:16]


def half_rows(fields: dict) -> dict[str, np.ndarray]:
    """The graph, tactical features and targets of every training cutoff (every second of play) of a half, cached:
    PER_NODE arrays (cutoffs, nodes, ...) with the tracked nodes first, PER_ROW arrays (cutoffs, ...)."""
    path = CACHE / f"half_{fingerprint(fields)}_v{VERSION}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files}
    positions = np.concatenate([fields["home"], fields["away"]], axis=1)
    rows = {name: [] for name in (*PER_NODE, *PER_ROW)}
    for cutoff in training_cutoffs(fields, 1):
        past = history(fields, cutoff)
        graph = tracked_only(cutoff_graph(past))
        later = cutoff + POSITION_KNOTS_S * FRAMERATE
        future = np.full((len(later), positions.shape[1], 2), np.nan)
        future[later < len(positions)] = positions[later[later < len(positions)]]
        moved = (np.moveaxis(future, 0, 1) - graph["start"][:, None]) * graph["direction"]  # (players, knots, 2)
        moved = np.concatenate([moved, np.full_like(moved[:1], np.nan)])  # the ball's node has no position target
        later = cutoff + CONTROL_KNOTS_S * FRAMERATE
        control = np.full(len(later), np.nan)
        control[later < len(fields["control"])] = fields["control"][later[later < len(fields["control"])], 0]
        current = graph["graph"][0] + 0.5
        for name in ("nodes", "mask", "lqr_change", "slots", "start", "direction", "home_players", "graph"):
            rows[name].append(graph[name])
        rows["position_targets"].append(moved[graph["slots"]])
        rows["control_targets"].append(control - current)
        rows["tactical"].append(tactical_features.features_at_cutoff(past))
        rows["cutoff"].append(cutoff)
        rows["current"].append(current)
    result = {name: padded(rows[name], fill) for name, fill in PER_NODE.items()}
    result |= {name: np.array(rows[name]) for name in PER_ROW}
    write_atomically(path, lambda file: np.savez(file, **result))
    return result


def joined_halves(parts: list[dict]) -> dict[str, np.ndarray]:
    """half_rows of several halves in one set of arrays (node arrays widened to the widest), with `half` the index
    of each row's half in `parts`."""
    joined = {}
    for name, fill in PER_NODE.items():
        widest = max(part[name].shape[1] for part in parts)
        joined[name] = np.concatenate([widened(part[name], widest, fill) for part in parts])
    for name in PER_ROW:
        joined[name] = np.concatenate([part[name] for part in parts])
    joined["half"] = np.concatenate([np.full(len(part["cutoff"]), index) for index, part in enumerate(parts)])
    return joined


def widened(value: np.ndarray, width: int, fill) -> np.ndarray:
    """`value` (rows, nodes, ...) with `width` node slots, the new ones `fill`."""
    extra = np.full((value.shape[0], width - value.shape[1], *value.shape[2:]), fill, dtype=value.dtype)
    return np.concatenate([value, extra], axis=1)


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    """Two linear layers with a SiLU between."""
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, outputs))


class GraphNet(nn.Module):
    """Message passing over all pairs of tracked nodes; `node_outputs` per node and/or `graph_outputs` per graph
    (graph_network.GraphNetwork is its forecast in numpy)."""

    def __init__(self, node_features: int, graph_features: int, node_outputs: int = 0, graph_outputs: int = 0):
        super().__init__()
        self.encode = mlp(node_features + graph_features, HIDDEN)
        self.sender = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(ROUNDS))
        self.receiver = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN, bias=False) for _ in range(ROUNDS))
        self.edge = nn.ModuleList(nn.Linear(4, HIDDEN, bias=False) for _ in range(ROUNDS))
        self.message = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(ROUNDS))
        self.update = nn.ModuleList(mlp(2 * HIDDEN, HIDDEN) for _ in range(ROUNDS))
        self.norm = nn.ModuleList(nn.LayerNorm(HIDDEN) for _ in range(ROUNDS))
        self.node_head = mlp(HIDDEN, node_outputs) if node_outputs else None
        self.graph_head = mlp(3 * HIDDEN + graph_features, graph_outputs) if graph_outputs else None
        self.scale = torch.tensor([HALF_LENGTH_M, HALF_WIDTH_M])

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor, graph: torch.Tensor) -> dict:
        batch, count, _ = nodes.shape
        xy = nodes[..., :2] * self.scale
        apart = xy[:, None, :, :] - xy[:, :, None, :]  # [b, i, j]: node j's position from node i
        distance = apart.norm(dim=-1, keepdim=True)
        side = nodes[..., HOME_COLUMN : HOME_COLUMN + 3]  # home, away, ball flags
        same_side = (side[:, :, None, :] * side[:, None, :, :]).sum(-1, keepdim=True)
        edges = torch.cat([apart / 20, distance / 20, same_side], dim=-1)
        pairs = mask[:, :, None] & mask[:, None, :] & ~torch.eye(count, dtype=torch.bool)
        senders_per_node = pairs.sum(2, keepdim=True).clamp(min=1)

        state = self.encode(torch.cat([nodes, graph[:, None].expand(batch, count, -1)], dim=-1))
        for round_ in range(ROUNDS):
            # the message's first layer, split so that its node parts are computed once per node, not per pair
            first = (
                self.receiver[round_](state)[:, :, None]
                + self.sender[round_](state)[:, None]
                + self.edge[round_](edges)
            )
            messages = self.message[round_](nn.functional.silu(first)) * pairs[..., None]
            received = messages.sum(2) / senders_per_node
            state = self.norm[round_](state + self.update[round_](torch.cat([state, received], dim=-1)))

        outputs = {}
        if self.node_head is not None:
            outputs["nodes"] = self.node_head(state)
        if self.graph_head is not None:
            pooled = []
            for flag in range(3):
                chosen = (side[..., flag] > 0.5) & mask
                pooled.append((state * chosen[..., None]).sum(1) / chosen.sum(1, keepdim=True).clamp(min=1))
            outputs["graph"] = self.graph_head(torch.cat([*pooled, graph], dim=-1))
        return outputs


def transformed(batch: dict, mirror: bool, swap: bool) -> dict:
    """The batch seen in a mirror (y to -y) and/or with the teams swapped (a half turn, home and away exchanged,
    control to 1 - control); targets and the LQR's changes turned the same way."""
    batch = dict(batch)
    nodes, graph = batch["nodes"].clone(), batch["graph"].clone()
    if mirror:
        nodes[..., Y_COLUMNS] *= -1
    if swap:
        nodes[..., X_COLUMNS + Y_COLUMNS] *= -1
        nodes[..., [HOME_COLUMN, AWAY_COLUMN]] = nodes[..., [AWAY_COLUMN, HOME_COLUMN]]
        graph[:, :GRAPH_SIGNS] *= -1
        graph[:, [GRAPH_SIGNS, GRAPH_SIGNS + 1]] = graph[:, [GRAPH_SIGNS + 1, GRAPH_SIGNS]]
        batch["control_targets"] = -batch["control_targets"]
    batch["nodes"], batch["graph"] = nodes, graph
    for name in ("lqr_change", "position_targets"):
        turned = batch[name].clone()
        if mirror:
            turned[..., 1] *= -1
        if swap:
            turned *= -1
        batch[name] = turned
    return batch


def loss_of(kind: str, model: GraphNet, batch: dict) -> torch.Tensor:
    """Graph positions: the Huber loss (m) of the players' positions; graph control: the absolute error (pp) of the
    control."""
    outputs = model(batch["nodes"], batch["mask"], batch["graph"])
    if kind == "graph_positions":
        change = batch["lqr_change"] + outputs["nodes"].reshape(batch["lqr_change"].shape)
        known = torch.isfinite(batch["position_targets"]) & batch["mask"][..., None, None]
        error = change - torch.nan_to_num(batch["position_targets"])
        return nn.functional.huber_loss(error[known], torch.zeros_like(error[known]), delta=HUBER_M)
    known = torch.isfinite(batch["control_targets"])
    return 100 * (outputs["graph"] - torch.nan_to_num(batch["control_targets"]))[known].abs().mean()


def batches(data: dict, rows: np.ndarray, shuffle: bool, generator: np.random.Generator | None = None):
    """Tensors of the data's `rows`, BATCH at a time, with as many node slots as the batch needs."""
    order = generator.permutation(rows) if shuffle else rows
    for first in range(0, len(order), BATCH):
        chosen = order[first : first + BATCH]
        slots = int(data["mask"][chosen].sum(1).max())
        batch = {}
        for name in ("nodes", "mask", "graph", "lqr_change", "position_targets", "control_targets"):
            value = data[name][chosen]
            value = value[:, :slots] if name in PER_NODE else value
            batch[name] = torch.from_numpy(value if name == "mask" else value.astype(np.float32))
        yield batch


def train(kind: str, data: dict, training: np.ndarray, validation: np.ndarray, seed: int) -> tuple[dict, float]:
    """The weights (numpy, by state_dict name) of a GraphNet for `kind` trained on the rows `training` of
    `data` (joined_halves) with random mirrors and swaps, at the epoch with the lowest loss on the rows `validation`;
    and that loss."""
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    outputs = (
        {"node_outputs": len(POSITION_KNOTS_S) * 2}
        if kind == "graph_positions"
        else {"graph_outputs": len(CONTROL_KNOTS_S)}
    )
    model = GraphNet(data["nodes"].shape[2], data["graph"].shape[1], **outputs)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_state, waited = np.inf, None, 0
    started = time.monotonic()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in batches(data, training, shuffle=True, generator=generator):
            batch = transformed(batch, mirror=generator.random() < 0.5, swap=generator.random() < 0.5)
            optimiser.zero_grad()
            loss_of(kind, model, batch).backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            losses = [
                (loss_of(kind, model, batch).item(), len(batch["mask"])) for batch in batches(data, validation, False)
            ]
        loss = sum(value * size for value, size in losses) / sum(size for _, size in losses)
        if loss < best:
            best, best_state, waited = loss, {name: value.clone() for name, value in model.state_dict().items()}, 0
        else:
            waited += 1
        earliest, latest = min(PATIENCE - waited, MAX_EPOCHS - epoch), MAX_EPOCHS - epoch  # epochs before it stops
        per_epoch = (time.monotonic() - started) / epoch
        print(
            f"{kind} epoch {epoch}: validation loss {loss:.3f}; {duration(per_epoch * earliest)} to "
            f"{duration(per_epoch * latest)} left ({duration(per_epoch)} per epoch)",
            flush=True,
        )
        if waited >= PATIENCE:
            break
    return {name: value.numpy() for name, value in best_state.items()}, best


def trained_network(kind: str, halves: list[dict], seed: int = 0) -> dict[str, np.ndarray]:
    """The weights of the graph network `kind` ("graph_positions" or "graph_control") trained on every training
    cutoff of `halves` (two per match, in order) but the last match's second half, which stops the training; cached
    in CACHE by the halves' contents and the settings."""
    settings = [kind, seed, VERSION, HIDDEN, ROUNDS, BATCH, LEARNING_RATE, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE, HUBER_M]
    keys = [str(setting) for setting in settings] + [fingerprint(fields) for fields in halves]
    name = hashlib.sha1("|".join(keys).encode()).hexdigest()[:16]
    path = CACHE / f"network_{kind}_{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    data = joined_halves([half_rows(fields) for fields in halves])
    validation = np.flatnonzero(data["half"] == len(halves) - 1)
    training = np.flatnonzero(data["half"] != len(halves) - 1)
    weights, loss = train(kind, data, training, validation, seed)
    print(f"{kind} trained on {len(halves)} halves: validation loss {loss:.3f}", flush=True)
    write_atomically(path, lambda file: np.savez(file, **weights))
    return weights
