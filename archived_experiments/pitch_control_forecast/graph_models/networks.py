"""The graph network of options A and B, its training with the pitch's symmetries, and its forecasts.

Every node (player or ball) starts from its features and the graph features; each round of message passing adds to
it the mean over the other nodes of a message that depends on both nodes and on where they are from each other. Option
A reads a change of position at 1-10 s out of every player's node (added to the LQR's); option B reads the change of
the home control at 1-40 s out of the mean of the home, away and ball nodes."""

import numpy as np
import torch
from torch import nn

from graph_data import AWAY_COLUMN, HALF_LENGTH_M, HALF_WIDTH_M, HOME_COLUMN, X_COLUMNS, Y_COLUMNS

HIDDEN = 64
ROUNDS = 2
BATCH = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 40
PATIENCE = 4  # epochs without a better validation error before training stops
HUBER_M = 1.0
GRAPH_SIGNS = np.array([-1, -1, -1, -1, -1], dtype=np.float32)  # the first five graph features change sign with a swap


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    """Two linear layers with a SiLU between."""
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, outputs))


class GraphNet(nn.Module):
    """Message passing over all pairs of tracked nodes; `node_outputs` per node and/or `graph_outputs` per graph."""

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
            # the first layer of the message, split so that its node parts are computed once per node, not per pair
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
    nodes = batch["nodes"].clone()
    if mirror:
        nodes[..., Y_COLUMNS] *= -1
    if swap:
        nodes[..., X_COLUMNS + Y_COLUMNS] *= -1
        nodes[..., [HOME_COLUMN, AWAY_COLUMN]] = nodes[..., [AWAY_COLUMN, HOME_COLUMN]]
        graph = batch["graph"].clone()
        graph[:, :5] *= -1
        graph[:, [5, 6]] = graph[:, [6, 5]]
        batch["graph"] = graph
    batch["nodes"] = nodes
    for name in ("lqr_change", "position_targets"):
        if name in batch:
            turned = batch[name].clone()
            if mirror:
                turned[..., 1] *= -1
            if swap:
                turned *= -1
            batch[name] = turned
    if swap and "control_targets" in batch:
        batch["control_targets"] = -batch["control_targets"]
    return batch


def loss_of(kind: str, model: GraphNet, batch: dict) -> torch.Tensor:
    """Option A: the Huber loss (m) of the players' positions; option B: the absolute error (pp) of the control."""
    outputs = model(batch["nodes"], batch["mask"], batch["graph"])
    if kind == "A":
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
            batch[name] = torch.from_numpy(value[:, :slots] if value.ndim > 2 or name == "mask" else value)
        yield batch


def train(kind: str, data: dict, training: np.ndarray, validation: np.ndarray, seed: int = 0) -> GraphNet:
    """A GraphNet for option `kind` trained on the rows `training` with random mirrors and swaps, stopped at the epoch
    with the lowest loss on the rows `validation`."""
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    outputs = {"node_outputs": data["lqr_change"].shape[2] * 2} if kind == "A" else {"graph_outputs": 40}
    model = GraphNet(data["nodes"].shape[2], data["graph"].shape[1], **outputs)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_state, waited = np.inf, None, 0
    for _ in range(MAX_EPOCHS):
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
            best, best_state, waited = loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.best_loss = best
    return model


def forecast(kind: str, model: GraphNet, data: dict, rows: np.ndarray) -> np.ndarray:
    """The model's output at `rows`, averaged over the four views (as is, mirrored, swapped, both) turned back:
    option A the players' changes of position (rows, slots, knots, 2) (turned), option B the control's (rows, 40)."""
    model.eval()
    results = []
    with torch.no_grad():
        for batch in batches(data, rows, shuffle=False):
            views = []
            for mirror in (False, True):
                for swap in (False, True):
                    seen = transformed(batch, mirror, swap)
                    outputs = model(seen["nodes"], seen["mask"], seen["graph"])
                    if kind == "A":
                        change = seen["lqr_change"] + outputs["nodes"].reshape(seen["lqr_change"].shape)
                        if swap:
                            change = -change
                        if mirror:
                            change[..., 1] *= -1
                        padded = torch.zeros(data["lqr_change"].shape[1:], dtype=change.dtype)[None].repeat(
                            len(change), 1, 1, 1
                        )
                        padded[:, : change.shape[1]] = change
                        views.append(padded)
                    else:
                        views.append(-outputs["graph"] if swap else outputs["graph"])
            results.append(torch.stack(views).mean(0).numpy())
    return np.concatenate(results)
