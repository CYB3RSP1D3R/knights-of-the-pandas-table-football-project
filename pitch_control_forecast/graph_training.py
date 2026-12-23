"""Training of the graph networks of graph_stack.py with torch (graph_network.py forecasts with numpy from the weights
trained here). Graph positions learns a correction of every player's LQR change of position at 1-10 s (Huber loss in
m), graph control the change of the home control at 1-40 s (absolute error in pp), both with random mirrors and swaps
of the pitch, kept at the epoch with the lowest loss on a validation half. Not part of the submission.

Graph control's network can be built and trained otherwise (Design, set in CONTROL_DESIGN; pipelines.forecast sets it
from its arguments), as in TacticAI: attention over the messages, the four views grouped in every round, more rounds,
TacticAI's training schedule. Training runs on a GPU if torch sees one (DEVICE): an NVIDIA card through CUDA or a
Radeon through ROCm, which torch also calls "cuda".

The graphs of every training cutoff of a half and the trained networks are cached in CACHE, keyed by the halves'
contents and the settings, so that refitting on the same matches (as the pipeline's leave-one-match-out does) reuses
them. A network in training is saved after every epoch, so that after a crash or a power cut it carries on from there.

The networks and their TacticAI-style options follow TacticAI (graph_network.py has the references):
Wang, Veličković, Hennes et al. (2024), TacticAI: an AI assistant for football tactics, Nature Communications 15, 1906.
https://doi.org/10.1038/s41467-024-45965-x

Acknowledgements: We used Claude Code to help write the training (half_rows, Design, GraphNet, edges_and_pairs,
turned_inputs, transformed, loss_of, train, trained_network, training_device), and we validated the results by
training the model and by running on the data data."""

import hashlib
import time
from dataclasses import dataclass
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
from pitch_control_forecast.graph_network import MASKED, PARTNERS, VIEWS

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
HEADS = 8  # attention heads (TacticAI's), each weighing its own HIDDEN // HEADS of a message's features
STEP_BUDGET = 50_000  # training steps of the "budget" schedule (TacticAI's), rounded to whole epochs
BUDGET_LEARNING_RATE = 1e-4  # TacticAI's
EDGE_FEATURES = 4  # graph_network.edges_and_pairs
DEVICE = "auto"  # torch's device to train on; "auto": a GPU if torch sees one (training_device), else the CPU
PER_ROW = ("graph", "control_targets", "tactical", "cutoff", "direction", "current", "home_players")
PER_NODE = {"nodes": 0.0, "mask": False, "lqr_change": 0.0, "slots": -1, "position_targets": np.nan, "start": np.nan}


@dataclass(frozen=True)
class Design:
    """How a graph network is built and trained; the default is the one graph positions and graph control were built
    with. attention: every node weighs the messages it receives (HEADS heads, as GATv2) instead of averaging them;
    grouped: the four views of the pitch go through every round together, each paired with each of the others
    (TacticAI's group convolution), for graph control's output only; rounds: of message passing; schedule: "patience"
    (LEARNING_RATE, stopped after PATIENCE epochs without a better validation loss, MAX_EPOCHS at most) or "budget"
    (BUDGET_LEARNING_RATE for STEP_BUDGET steps). Either way the weights kept are those of the epoch with the lowest
    validation loss."""

    attention: bool = False
    grouped: bool = False
    rounds: int = ROUNDS
    schedule: str = "patience"

    def __post_init__(self):
        if self.schedule not in ("patience", "budget") or self.rounds < 1:
            raise ValueError(f"no such design: {self}")

    def settings(self) -> list:
        """What the cache key adds for this design to the default's settings: nothing for the default, so that the
        networks cached before there were designs are found."""
        added = [f"attention, {HEADS} heads"] if self.attention else []
        added += ["grouped views"] if self.grouped else []
        added += [f"budget of {STEP_BUDGET} steps at {BUDGET_LEARNING_RATE}"] if self.schedule == "budget" else []
        return added


CONTROL_DESIGN = Design()  # graph control's; graph positions always has the default


def fingerprint(fields: dict) -> str:
    """A short hash of a half's positions and control, to key the cache."""
    digest = hashlib.sha1()
    for name in ("home", "away", "ball", "control"):
        digest.update(np.ascontiguousarray(fields[name]).tobytes())
    return digest.hexdigest()[:16]


def half_rows(fields: dict) -> dict[str, np.ndarray]:
    """The graph, tactical features and targets of every training cutoff (every second of play) of a half, cached:
    PER_NODE arrays (cutoffs, nodes, ...) with the tracked nodes first, PER_ROW arrays (cutoffs, ...)."""
    path = half_rows_path(fingerprint(fields))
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
    (graph_network.GraphNetwork is its forecast in numpy), built as `design` says. A grouped network takes the batch
    as is and makes the four views itself; its graph output is already turned back and averaged over them."""

    def __init__(
        self,
        node_features: int,
        graph_features: int,
        node_outputs: int = 0,
        graph_outputs: int = 0,
        design: Design = Design(),
    ):
        super().__init__()
        if design.grouped and node_outputs:
            raise ValueError("grouped views are built for graph control's output only")
        self.design = design
        width = 2 if design.grouped else 1  # a grouped round reads every node in two views
        rounds = range(design.rounds)
        self.encode = mlp(node_features + graph_features, HIDDEN)
        self.sender = nn.ModuleList(nn.Linear(width * HIDDEN, HIDDEN) for _ in rounds)
        self.receiver = nn.ModuleList(nn.Linear(width * HIDDEN, HIDDEN, bias=False) for _ in rounds)
        self.edge = nn.ModuleList(nn.Linear(width * EDGE_FEATURES, HIDDEN, bias=False) for _ in rounds)
        self.message = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in rounds)
        if design.attention:
            self.attend = nn.ModuleList(nn.Linear(HIDDEN, HEADS) for _ in rounds)
        self.update = nn.ModuleList(mlp((width + 1) * HIDDEN, HIDDEN) for _ in rounds)
        self.norm = nn.ModuleList(nn.LayerNorm(HIDDEN) for _ in rounds)
        self.node_head = mlp(HIDDEN, node_outputs) if node_outputs else None
        self.graph_head = mlp(3 * HIDDEN + graph_features, graph_outputs) if graph_outputs else None
        self.register_buffer("scale", torch.tensor([HALF_LENGTH_M, HALF_WIDTH_M]), persistent=False)
        if design.grouped:  # saved with the weights, which tells graph_network.GraphNetwork to group the views
            self.register_buffer("grouped_views", torch.ones(()))

    def forward(self, nodes: torch.Tensor, mask: torch.Tensor, graph: torch.Tensor) -> dict:
        if self.design.grouped:
            views = [turned_inputs(nodes, graph, mirror, swap) for mirror, swap in VIEWS]
            nodes, graph = torch.stack([view[0] for view in views], 1), torch.stack([view[1] for view in views], 1)
            mask = mask[:, None]  # (graphs, views, nodes, ...) from here on
        edges, pairs = edges_and_pairs(nodes, mask, self.scale)
        state = self.encode(torch.cat([nodes, graph[..., None, :].expand(*nodes.shape[:-1], -1)], dim=-1))
        for round_ in range(self.design.rounds):
            if self.design.grouped:
                # TacticAI's group convolution: every view read together with each view (itself included) as seen
                # through it, the updates averaged
                updates = [
                    self.passed(
                        round_,
                        torch.cat([state, state[:, partners]], dim=-1),
                        torch.cat([edges, edges[:, partners]], dim=-1),
                        pairs,
                    )
                    for partners in PARTNERS
                ]
                update = torch.stack(updates).mean(0)
            else:
                update = self.passed(round_, state, edges, pairs)
            state = self.norm[round_](state + update)

        outputs = {}
        if self.node_head is not None:
            outputs["nodes"] = self.node_head(state)
        if self.graph_head is not None:
            side = nodes[..., HOME_COLUMN : HOME_COLUMN + 3]  # home, away, ball flags
            pooled = []
            for flag in range(3):
                chosen = (side[..., flag] > 0.5) & mask
                pooled.append((state * chosen[..., None]).sum(-2) / chosen.sum(-1, keepdim=True).clamp(min=1))
            outputs["graph"] = self.graph_head(torch.cat([*pooled, graph], dim=-1))
            if self.design.grouped:  # a swapped view forecasts the away team's change
                signs = torch.tensor([-1.0 if swap else 1.0 for _, swap in VIEWS], device=nodes.device)
                outputs["graph"] = (outputs["graph"] * signs[:, None]).mean(1)
        return outputs

    def passed(self, round_: int, state: torch.Tensor, edges: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        """What a round adds to every node's `state` (..., nodes, features), from the messages it receives from the
        other nodes over `pairs` (..., nodes, nodes) with `edges` (..., nodes, nodes, edge features)."""
        # the message's first layer, split so that its node parts are computed once per node, not per pair
        first = (
            self.receiver[round_](state)[..., :, None, :]
            + self.sender[round_](state)[..., None, :, :]
            + self.edge[round_](edges)
        )
        hidden = nn.functional.silu(first)
        if self.design.attention:
            messages = self.message[round_](hidden)
            scores = self.attend[round_](hidden).masked_fill(
                ~pairs[..., None], MASKED
            )  # (..., receivers, senders, heads)
            weights = torch.softmax(scores, dim=-2) * pairs[..., None]  # a node with no sender receives nothing
            received = (weights[..., None] * messages.unflatten(-1, (HEADS, -1))).sum(-3).flatten(-2)
        else:
            messages = self.message[round_](hidden) * pairs[..., None]
            received = messages.sum(-2) / pairs.sum(-1, keepdim=True).clamp(min=1)
        return self.update[round_](torch.cat([state, received], dim=-1))


def edges_and_pairs(nodes: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """graph_network.edges_and_pairs in torch: the features of every pair of nodes and whether both are tracked and
    distinct. `scale`: the half length and width of the pitch, in m."""
    xy = nodes[..., :2] * scale
    apart = xy[..., None, :, :] - xy[..., :, None, :]  # [..., i, j]: node j's position from node i
    distance = apart.norm(dim=-1, keepdim=True)
    side = nodes[..., HOME_COLUMN : HOME_COLUMN + 3]  # home, away, ball flags
    same_side = (side[..., :, None, :] * side[..., None, :, :]).sum(-1, keepdim=True)
    edges = torch.cat([apart / 20, distance / 20, same_side], dim=-1)
    distinct = ~torch.eye(nodes.shape[-2], dtype=torch.bool, device=nodes.device)
    return edges, mask[..., :, None] & mask[..., None, :] & distinct


def turned_inputs(
    nodes: torch.Tensor, graph: torch.Tensor, mirror: bool, swap: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """graph_network.transformed in torch: the nodes and graph features seen in a mirror and/or with the teams
    swapped."""
    nodes, graph = nodes.clone(), graph.clone()
    if mirror:
        nodes[..., Y_COLUMNS] *= -1
    if swap:
        nodes[..., X_COLUMNS + Y_COLUMNS] *= -1
        nodes[..., [HOME_COLUMN, AWAY_COLUMN]] = nodes[..., [AWAY_COLUMN, HOME_COLUMN]]
        graph[..., :GRAPH_SIGNS] *= -1
        graph[..., [GRAPH_SIGNS, GRAPH_SIGNS + 1]] = graph[..., [GRAPH_SIGNS + 1, GRAPH_SIGNS]]
    return nodes, graph


def transformed(batch: dict, mirror: bool, swap: bool) -> dict:
    """The batch seen in a mirror (y to -y) and/or with the teams swapped (a half turn, home and away exchanged,
    control to 1 - control); targets and the LQR's changes turned the same way."""
    batch = dict(batch)
    batch["nodes"], batch["graph"] = turned_inputs(batch["nodes"], batch["graph"], mirror, swap)
    if swap:
        batch["control_targets"] = -batch["control_targets"]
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


def train(
    kind: str,
    data: dict,
    training: np.ndarray,
    validation: np.ndarray,
    seed: int,
    design: Design = Design(),
    checkpoint: Path | None = None,
) -> tuple[dict, float]:
    """The weights (numpy, by state_dict name) of a GraphNet for `kind` built and trained as `design` says on the rows
    `training` of `data` (joined_halves), with random mirrors and swaps unless it groups the views, at the epoch with
    the lowest loss on the rows `validation`; and that loss. With a `checkpoint` path, the training is saved there
    after every epoch and, if it is there already, carried on from it."""
    device = training_device()
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    outputs = (
        {"node_outputs": len(POSITION_KNOTS_S) * 2}
        if kind == "graph_positions"
        else {"graph_outputs": len(CONTROL_KNOTS_S)}
    )
    model = GraphNet(data["nodes"].shape[2], data["graph"].shape[1], **outputs, design=design).to(device)
    budget = design.schedule == "budget"
    learning_rate = BUDGET_LEARNING_RATE if budget else LEARNING_RATE
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = -(-len(training) // BATCH)
    epochs = max(round(STEP_BUDGET / steps_per_epoch), 1) if budget else MAX_EPOCHS
    patience = epochs if budget else PATIENCE  # the budget is spent in full
    done, best, best_state, waited = 0, np.inf, None, 0
    if checkpoint is not None and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        generator.bit_generator.state = saved["generator"]
        done, best, best_state, waited = saved["epoch"], saved["best"], saved["best state"], saved["waited"]
        print(f"{kind}: carrying on after epoch {done} (validation loss {best:.3f} so far)", flush=True)
    print(f"{kind}: training on {device_name(device)}, {epochs} epochs at most", flush=True)
    started = time.monotonic()
    for epoch in range(done + 1, epochs + 1):
        if waited >= patience:  # stopped (also when carrying on from a training that had stopped)
            break
        model.train()
        for batch in batches(data, training, shuffle=True, generator=generator):
            if not design.grouped:  # a grouped network sees all four views anyway
                batch = transformed(batch, mirror=generator.random() < 0.5, swap=generator.random() < 0.5)
            optimiser.zero_grad()
            loss_of(kind, model, on(device, batch)).backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            losses = [
                (loss_of(kind, model, on(device, batch)).item(), len(batch["mask"]))
                for batch in batches(data, validation, False)
            ]
        loss = sum(value * size for value, size in losses) / sum(size for _, size in losses)
        if loss < best:
            best, waited = loss, 0
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            waited += 1
        if checkpoint is not None:
            saved = {"model": model.state_dict(), "optimiser": optimiser.state_dict(), "epoch": epoch, "best": best}
            saved |= {"best state": best_state, "waited": waited, "generator": generator.bit_generator.state}
            write_atomically(checkpoint, lambda file: torch.save(saved, file))
        earliest, latest = min(patience - waited, epochs - epoch), epochs - epoch  # epochs before it stops
        per_epoch = (time.monotonic() - started) / (epoch - done)
        print(
            f"{kind} epoch {epoch}: validation loss {loss:.3f}; {duration(per_epoch * earliest)} to "
            f"{duration(per_epoch * latest)} left ({duration(per_epoch)} per epoch)",
            flush=True,
        )
    return {name: value.cpu().numpy() for name, value in best_state.items()}, best


def on(device: torch.device, batch: dict) -> dict:
    """The batch's tensors on `device`."""
    return {name: value.to(device) for name, value in batch.items()}


def training_device() -> torch.device:
    """DEVICE; "auto" is a GPU if torch sees one (an NVIDIA card through CUDA, or a Radeon through ROCm, which torch
    also calls "cuda"), else the CPU."""
    if DEVICE != "auto":
        return torch.device(DEVICE)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name(device: torch.device) -> str:
    """`device` named for the log, with the GPU's model and whether it runs through ROCm."""
    if device.type != "cuda":
        return str(device)
    through = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
    return f"{torch.cuda.get_device_name(device)} ({through})"


def trained_network(kind: str, halves: list[dict], seed: int = 0) -> dict[str, np.ndarray]:
    """The weights of the graph network `kind` ("graph_positions" or "graph_control", built as CONTROL_DESIGN says)
    trained on every training cutoff of `halves` (two per match, in order) but the last match's second half, which
    picks the epoch; cached in CACHE by the halves' contents and the settings."""
    fingerprints = [fingerprint(fields) for fields in halves]
    if not network_path(kind, fingerprints, seed).exists():
        for fields in halves:
            half_rows(fields)  # cached, for network_of_cached_halves to read
    return network_of_cached_halves(kind, fingerprints, seed)


def network_path(kind: str, fingerprints: list[str], seed: int = 0) -> Path:
    """Where trained_network caches the network `kind` trained on the halves of `fingerprints`, with `seed`."""
    design = CONTROL_DESIGN if kind == "graph_control" else Design()
    settings = [kind, seed, VERSION, HIDDEN, design.rounds, BATCH, LEARNING_RATE, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE]
    keys = [str(setting) for setting in [*settings, HUBER_M, *design.settings()]] + fingerprints
    return CACHE / f"network_{kind}_{hashlib.sha1('|'.join(keys).encode()).hexdigest()[:16]}.npz"


def network_of_cached_halves(kind: str, fingerprints: list[str], seed: int = 0) -> dict[str, np.ndarray]:
    """trained_network's weights from the halves of `fingerprints`, whose half_rows must be cached already."""
    path = network_path(kind, fingerprints, seed)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return {key: saved[key] for key in saved.files}
    data = joined_halves([in_float32(cached_half_rows(name)) for name in fingerprints])
    validation = np.flatnonzero(data["half"] == len(fingerprints) - 1)
    training = np.flatnonzero(data["half"] != len(fingerprints) - 1)
    checkpoint = path.with_name(f"{path.stem}_training.pt")
    design = CONTROL_DESIGN if kind == "graph_control" else Design()
    weights, loss = train(kind, data, training, validation, seed, design, checkpoint)
    print(f"{kind} trained on {len(fingerprints)} halves: validation loss {loss:.3f}", flush=True)
    write_atomically(path, lambda file: np.savez(file, **weights))
    checkpoint.unlink(missing_ok=True)
    return weights


def cached_half_rows(name: str) -> dict[str, np.ndarray]:
    """half_rows of the half with fingerprint `name`, read from CACHE."""
    with np.load(half_rows_path(name), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def in_float32(rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`rows` with float64 arrays as float32, as batches give them to the network anyway: half the memory."""
    return {name: value.astype(np.float32) if value.dtype == np.float64 else value for name, value in rows.items()}


def half_rows_path(name: str) -> Path:
    """Where half_rows caches the rows of the half with fingerprint `name`."""
    return CACHE / f"half_{name}_v{VERSION}.npz"


def cache_half_rows(fields: dict) -> None:
    """Compute and cache the half_rows of a half (fields); for a worker process."""
    half_rows(fields)


def train_in_worker(kind: str, fingerprints: list[str], device: str, design: "Design", threads: int) -> None:
    """Train and cache network_of_cached_halves(kind, fingerprints) in a worker process, with the main process's
    DEVICE and CONTROL_DESIGN, on `threads` threads."""
    global DEVICE, CONTROL_DESIGN, THREADS
    DEVICE, CONTROL_DESIGN, THREADS = device, design, threads
    network_of_cached_halves(kind, fingerprints)
