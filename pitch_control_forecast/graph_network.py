"""The graph network's forecast in numpy, from the weights graph_training.py trains with torch (the names of its
state_dict). Every node starts from its features and the graph's; each round of message passing adds to it the mean
over the other tracked nodes of a message that depends on both nodes and on where they are from each other. Graph
positions reads a change of position at 1-10 s out of every player's node (added to the LQR's); graph control reads
the change of the home control at 1-40 s out of the mean of the home, away and ball nodes. Forecasts average the four
views of the pitch's symmetries (as is, mirrored left-right, home and away swapped, both).

Acknowledgements: We used Claude Code to help write the network in numpy (GraphNetwork, transformed), and we validated
the results by running the model and by running on the data data."""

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


def silu(values: np.ndarray) -> np.ndarray:
    return values / (1 + np.exp(-values))


class GraphNetwork:
    """A trained graph network: `weights` maps torch's state_dict names to arrays."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.weights = {name: np.asarray(value, dtype=np.float64) for name, value in weights.items()}
        self.rounds = sum(name.startswith("sender.") and name.endswith(".weight") for name in self.weights)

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
        nodes: (graphs, nodes, NODE_FEATURES), mask: (graphs, nodes) bool, graph: (graphs, graph features)."""
        nodes, graph = nodes.astype(np.float64), graph.astype(np.float64)
        count = nodes.shape[1]
        xy = nodes[..., :2] * [HALF_LENGTH_M, HALF_WIDTH_M]
        apart = xy[:, None, :, :] - xy[:, :, None, :]  # [b, i, j]: node j's position from node i
        distance = np.linalg.norm(apart, axis=-1, keepdims=True)
        side = nodes[..., HOME_COLUMN : HOME_COLUMN + 3]  # home, away, ball flags
        same_side = (side[:, :, None, :] * side[:, None, :, :]).sum(-1, keepdims=True)
        edges = np.concatenate([apart / 20, distance / 20, same_side], axis=-1)
        pairs = mask[:, :, None] & mask[:, None, :] & ~np.eye(count, dtype=bool)
        senders_per_node = np.maximum(pairs.sum(2, keepdims=True), 1)

        state = self.mlp("encode", np.concatenate([nodes, np.repeat(graph[:, None], count, axis=1)], axis=-1))
        for round_ in range(self.rounds):
            first = (
                self.linear(f"receiver.{round_}", state)[:, :, None]
                + self.linear(f"sender.{round_}", state)[:, None]
                + self.linear(f"edge.{round_}", edges)
            )
            messages = self.linear(f"message.{round_}", silu(first)) * pairs[..., None]
            received = messages.sum(2) / senders_per_node
            update = self.mlp(f"update.{round_}", np.concatenate([state, received], axis=-1))
            state = self.layer_norm(f"norm.{round_}", state + update)

        outputs = {}
        if "node_head.0.weight" in self.weights:
            outputs["nodes"] = self.mlp("node_head", state)
        if "graph_head.0.weight" in self.weights:
            pooled = []
            for flag in range(3):
                chosen = (side[..., flag] > 0.5) & mask
                pooled.append((state * chosen[..., None]).sum(1) / np.maximum(chosen.sum(1, keepdims=True), 1))
            outputs["graph"] = self.mlp("graph_head", np.concatenate([*pooled, graph], axis=-1))
        return outputs

    def forecast(self, nodes: np.ndarray, mask: np.ndarray, graph: np.ndarray) -> dict[str, np.ndarray]:
        """The outputs averaged over the four views, each turned back: "nodes" (graphs, nodes, knots, 2) the
        correction of the LQR's change of position (turned as the nodes), "graph" (graphs, 40) the change of the home
        control."""
        if len(nodes) > CHUNK:
            chunks = [
                self.forecast(*(part[first : first + CHUNK] for part in (nodes, mask, graph)))
                for first in range(0, len(nodes), CHUNK)
            ]
            return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
        views = {"nodes": [], "graph": []}
        for mirror in (False, True):
            for swap in (False, True):
                seen_nodes, seen_graph = transformed(nodes, graph, mirror, swap)
                for name, value in self.outputs(seen_nodes, mask, seen_graph).items():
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
