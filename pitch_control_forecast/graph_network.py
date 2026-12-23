"""The graph network's forecast in numpy, from the weights graph_training.py trains with torch (the names of its
state_dict). Every node starts from its features and the graph's; each round of message passing adds to it what it
receives from the other tracked nodes: a message that depends on both nodes and on where they are from each other,
averaged, or, with attention, weighted by weights the network learns (as GATv2, one set per attention head). Graph
positions reads a change of position at 1-10 s out of every player's node (added to the LQR's); graph control reads
the change of the home control at 1-40 s out of the mean of the home, away and ball nodes. Forecasts average the four
views of the pitch's symmetries (as is, mirrored left-right, home and away swapped, both). A grouped network (as
TacticAI's group convolution) passes the four views through every round together, each view paired with each of the
others, instead of each on its own.

The design follows TacticAI: the players and the ball as the nodes of a graph that passes messages, the four views of
the pitch's symmetries averaged, and, as options, its group convolution over the views and its GATv2 attention.

Wang, Veličković, Hennes et al. (2024), TacticAI: an AI assistant for football tactics, Nature Communications 15, 1906.
https://doi.org/10.1038/s41467-024-45965-x
Brody, Alon & Yahav (2022), How Attentive are Graph Attention Networks?, ICLR 2022. https://arxiv.org/abs/2105.14491

Acknowledgements: We used Claude Code to help write the network in numpy (GraphNetwork, transformed, edges_and_pairs),
and we validated the results by running the model and by running on the data data."""

import numpy as np

from pitch_control_forecast.graph_features import (
    AWAY_COLUMN,
    GRAPH_SIGNS,
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    HOME_COLUMN,
    X_COLUMNS,
    Y_COLUMNS,
)

LAYER_NORM_EPSILON = 1e-5  # torch's default
CHUNK = 64  # graphs forecast at once: the messages of all pairs of nodes of a chunk are held in memory together
MASKED = -1e9  # the attention score of a pair that is not there, so that it gets no weight
# (mirror, swap) of each view: view v is mirrored if bit 1 of v is set and swapped if bit 0 is, so that view v seen
# through view g is view v ^ g
VIEWS = ((False, False), (False, True), (True, False), (True, True))
PARTNERS = [[view ^ seen for view in range(len(VIEWS))] for seen in range(len(VIEWS))]  # [g][v]: view v ^ g


def silu(values: np.ndarray) -> np.ndarray:
    return values / (1 + np.exp(-values))


class GraphNetwork:
    """A trained graph network: `weights` maps torch's state_dict names to arrays."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}
        self.rounds = sum(name.startswith("sender.") and name.endswith(".weight") for name in self.weights)
        self.attention = "attend.0.weight" in self.weights
        self.grouped = "grouped_views" in self.weights

    def linear(self, name: str, values: np.ndarray) -> np.ndarray:
        result = values @ self.weights[f"{name}.weight"].T
        bias = self.weights.get(f"{name}.bias")
        return result if bias is None else result + bias

    def mlp(self, name: str, values: np.ndarray) -> np.ndarray:
        """Two linear layers with a SiLU between (torch's nn.Sequential indices 0 and 2)."""
        return self.linear(f"{name}.2", silu(self.linear(f"{name}.0", values)))

    def layer_norm(self, name: str, values: np.ndarray) -> np.ndarray:
        mean = values.mean(axis=-1, keepdims=True)
        variance = values.var(axis=-1, keepdims=True)
        normed = (values - mean) / np.sqrt(variance + LAYER_NORM_EPSILON)
        return normed * self.weights[f"{name}.weight"] + self.weights[f"{name}.bias"]

    def outputs(self, nodes: np.ndarray, mask: np.ndarray, graph: np.ndarray) -> dict[str, np.ndarray]:
        """The raw outputs of one view: "nodes" (graphs, nodes, outputs) and/or "graph" (graphs, outputs).
        nodes: (graphs, nodes, NODE_FEATURES), mask: (graphs, nodes) bool, graph: (graphs, graph features). A grouped
        network takes the four VIEWS at once, nodes (graphs, views, nodes, NODE_FEATURES), mask (graphs, 1, nodes) and
        graph (graphs, views, graph features), and gives its outputs with a views axis after the graphs'."""
        nodes, graph = nodes.astype(np.float64), graph.astype(np.float64)
        edges, pairs = edges_and_pairs(nodes, mask)
        spread = np.broadcast_to(graph[..., None, :], (*nodes.shape[:-1], graph.shape[-1]))
        state = self.mlp("encode", np.concatenate([nodes, spread], axis=-1))
        for round_ in range(self.rounds):
            if self.grouped:
                # TacticAI's group convolution: every view read together with each view (itself included) as seen
                # through it, the updates averaged
                updates = [
                    self.update(
                        round_,
                        np.concatenate([state, state[:, partners]], axis=-1),
                        np.concatenate([edges, edges[:, partners]], axis=-1),
                        pairs,
                    )
                    for partners in PARTNERS
                ]
                update = np.mean(updates, axis=0)
            else:
                update = self.update(round_, state, edges, pairs)
            state = self.layer_norm(f"norm.{round_}", state + update)

        outputs = {}
        if "node_head.0.weight" in self.weights:
            outputs["nodes"] = self.mlp("node_head", state)
        if "graph_head.0.weight" in self.weights:
            side = nodes[..., HOME_COLUMN : HOME_COLUMN + 3]  # home, away, ball flags
            pooled = []
            for flag in range(3):
                chosen = (side[..., flag] > 0.5) & mask
                pooled.append((state * chosen[..., None]).sum(-2) / np.maximum(chosen.sum(-1, keepdims=True), 1))
            outputs["graph"] = self.mlp("graph_head", np.concatenate([*pooled, graph], axis=-1))
        return outputs

    def update(self, round_: int, state: np.ndarray, edges: np.ndarray, pairs: np.ndarray) -> np.ndarray:
        """What a round adds to every node's `state` (..., nodes, features), from the messages it receives from the
        other nodes over `pairs` (..., nodes, nodes) bool with `edges` (..., nodes, nodes, edge features)."""
        first = (
            self.linear(f"receiver.{round_}", state)[..., :, None, :]
            + self.linear(f"sender.{round_}", state)[..., None, :, :]
            + self.linear(f"edge.{round_}", edges)
        )
        hidden = silu(first)
        if self.attention:
            messages = self.linear(f"message.{round_}", hidden)
            scores = np.where(pairs[..., None], self.linear(f"attend.{round_}", hidden), MASKED)
            # softmax over the senders: (..., receivers, senders, heads)
            weights = np.exp(scores - scores.max(axis=-2, keepdims=True))
            weights = weights / weights.sum(axis=-2, keepdims=True) * pairs[..., None]
            heads = weights.shape[-1]
            split = messages.reshape(*messages.shape[:-1], heads, -1)  # each head weighs its own share of features
            received = (weights[..., None] * split).sum(-3).reshape(*messages.shape[:-2], -1)
        else:
            messages = self.linear(f"message.{round_}", hidden) * pairs[..., None]
            received = messages.sum(-2) / np.maximum(pairs.sum(-1, keepdims=True), 1)
        return self.mlp(f"update.{round_}", np.concatenate([state, received], axis=-1))

    def forecast(self, nodes: np.ndarray, mask: np.ndarray, graph: np.ndarray) -> dict[str, np.ndarray]:
        """The outputs averaged over the four views, each turned back: "nodes" (graphs, nodes, knots, 2) the
        correction of the LQR's change of position (turned as the nodes), "graph" (graphs, 40) the change of the home
        control."""
        chunk = CHUNK // len(VIEWS) if self.grouped else CHUNK
        if len(nodes) > chunk:
            chunks = [
                self.forecast(*(part[first : first + chunk] for part in (nodes, mask, graph)))
                for first in range(0, len(nodes), chunk)
            ]
            return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
        seen = [transformed(nodes, graph, mirror, swap) for mirror, swap in VIEWS]
        if self.grouped:
            together = self.outputs(
                np.stack([part[0] for part in seen], 1), mask[:, None], np.stack([part[1] for part in seen], 1)
            )
            per_view = [{name: value[:, view] for name, value in together.items()} for view in range(len(VIEWS))]
        else:
            per_view = [self.outputs(seen_nodes, mask, seen_graph) for seen_nodes, seen_graph in seen]
        views = {"nodes": [], "graph": []}
        for (mirror, swap), outputs in zip(VIEWS, per_view):
            for name, value in outputs.items():
                if name == "nodes":
                    value = value.reshape(*value.shape[:2], -1, 2)
                    if swap:
                        value = -value
                    if mirror:
                        value = value * [1, -1]
                elif swap:
                    value = -value
                views[name].append(value)
        return {name: np.mean(values, axis=0) for name, values in views.items() if values}


def edges_and_pairs(nodes: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The features of every pair of nodes (..., nodes, nodes, 4): where the second node is from the first (/20 m),
    how far (/20 m) and whether they are on the same side; and (..., nodes, nodes) bool, whether both are tracked and
    distinct."""
    xy = nodes[..., :2] * [HALF_LENGTH_M, HALF_WIDTH_M]
    apart = xy[..., None, :, :] - xy[..., :, None, :]  # [..., i, j]: node j's position from node i
    distance = np.linalg.norm(apart, axis=-1, keepdims=True)
    side = nodes[..., HOME_COLUMN : HOME_COLUMN + 3]  # home, away, ball flags
    same_side = (side[..., :, None, :] * side[..., None, :, :]).sum(-1, keepdims=True)
    edges = np.concatenate([apart / 20, distance / 20, same_side], axis=-1)
    pairs = mask[..., :, None] & mask[..., None, :] & ~np.eye(nodes.shape[-2], dtype=bool)
    return edges, pairs


def transformed(nodes: np.ndarray, graph: np.ndarray, mirror: bool, swap: bool) -> tuple[np.ndarray, np.ndarray]:
    """The nodes and graph features seen in a mirror (y to -y) and/or with the teams swapped (a half turn, home and
    away exchanged, the control to 1 - control)."""
    nodes, graph = nodes.copy(), graph.copy()
    if mirror:
        nodes[..., Y_COLUMNS] *= -1
    if swap:
        nodes[..., X_COLUMNS + Y_COLUMNS] *= -1
        nodes[..., [HOME_COLUMN, AWAY_COLUMN]] = nodes[..., [AWAY_COLUMN, HOME_COLUMN]]
        graph[..., :GRAPH_SIGNS] *= -1
        graph[..., [GRAPH_SIGNS, GRAPH_SIGNS + 1]] = graph[..., [GRAPH_SIGNS + 1, GRAPH_SIGNS]]
    return nodes, graph
