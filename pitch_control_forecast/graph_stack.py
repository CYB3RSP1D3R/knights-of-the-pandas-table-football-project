"""The graph stack, the control model we submit: a stack for the first 10 s after the cutoff, then the second-stage
ridge, with graph control blended in at 11-40 s.

- First stage: the slow LQR, a ridge on the control features and the tactical features (tactical_features.py), graph
  positions (the LQR's changes of position corrected by a graph network, then the Voronoi control) and graph control
  (a graph network that forecasts the change of the control), mixed at every second 1-10 s after the cutoff with
  weights of their own (each >= 0, summing to 1), fitted on forecasts the base models made of matches they were not
  fitted on.
- Second stage: a ridge (second_stage.py) on the history extended by the first stage's forecast and the possession
  model's, with the ball and the teams' shape (cutoff_extras).
- At every second 11-40 s, graph control's forecast blended with the second stage's, with a weight per second fitted
  on forecasts of every training match by a second stage fitted without it.

Fitting trains the graph networks with torch (graph_training.py, cached); forecasting does not need torch.

Acknowledgements: We used Claude Code to help write the graph stack (ControlModel, fitted_parts, held_out_changes,
base_changes, moved_control, slow_lqr_changes, blend_weights), and we validated the results
by running the model and by running on the data data."""

from os import PathLike
from pathlib import Path
from typing import Self

import numpy as np

from pitch_control_forecast import lqr, ridge, tactical_features
from pitch_control_forecast.fields import FRAMERATE, every_frame, history, home_control, training_cutoffs
from pitch_control_forecast.graph_features import CONTROL_KNOTS_S, batched, cutoff_graph, tracked_only
from pitch_control_forecast.graph_network import GraphNetwork
from pitch_control_forecast.second_stage import (
    SLOW_LQR_WEIGHT,
    TRAIN_EVERY_S,
    current,
    cutoff_extras,
    extended_history,
    fitted_stack_weights,
    joined_rows,
    possession_model,
    second_stage_features,
    training_ball_rows,
)

BASE_MODELS = ["slow LQR", "ridge with tactical features", "graph positions", "graph control"]
FIRST_KNOTS = 10  # the first stage's knots, 1-10 s after the cutoff; the second stage's are the 30 after
FIRST_STAGE_FRAMES = FIRST_KNOTS * FRAMERATE
BLEND_GRID = np.linspace(0, 1, 21)
WEIGHTS_FILE = "graph_stack.npz"  # every part's weights in one file
RIDGES = ("ridge with tactical features", "ball", "second stage")
NETWORKS = {"graph positions": "graph_positions", "graph control": "graph_control"}  # part: graph_training kind


class ControlModel:
    """The stack of BASE_MODELS for the first 10 s, then the second-stage ridge blended with graph control."""

    def __init__(self, submission_dir: PathLike | None = None):
        """An unfitted model; or, given `submission_dir`, the one `save` wrote to its WEIGHTS_FILE. The possession
        model's weights come from submission_dir or, if they are not there, from possession_forecast/."""
        self.parts = {name: ridge.ControlModel() for name in RIDGES}  # and the graph networks, GraphNetwork
        self.stack_weights = self.blend_weights = None  # (FIRST_KNOTS, BASE_MODELS), (second stage's knots,)
        self.lqr_weight = lqr.DEFAULT_WEIGHT  # of the LQR whose players' positions the second stage reads
        if submission_dir is not None:
            with np.load(Path(submission_dir) / WEIGHTS_FILE, allow_pickle=False) as saved:
                weights = {name: saved[name] for name in saved.files}
            for name in (*NETWORKS, *RIDGES):
                state = {key.removeprefix(f"{name}/"): value for key, value in weights.items() if key.startswith(name)}
                self.parts[name] = (
                    GraphNetwork(state) if name.startswith("graph") else ridge.ControlModel.from_state(state)
                )
            self.stack_weights, self.blend_weights = weights["stack weights"], weights["blend weights"]
            self.lqr_weight = float(weights["LQR weight"])
        self.possession = possession_model(submission_dir)

    def fit(self, halves: list[dict], progress=None, cross_fitted: list[bool] | None = None) -> Self:
        """Fit on whole halves (fields as pipelines.forecast.match_fields gives them), two per match in order. The
        base models are fitted without each match of `cross_fitted` (one flag per match; default every match) to
        forecast its cutoffs every TRAIN_EVERY_S s, from which the stack's weights, the second stage and the blend's
        weights learn; the other matches (outside data) are always trained on. Then the base models are fitted on
        every half. `progress`, if given, has its step(label) called after each match held out (e.g.
        data_loading.util.Progress)."""
        from pitch_control_forecast import graph_training  # torch: needed to fit only, not in the submission

        matches = [halves[first : first + 2] for first in range(0, len(halves), 2)]
        cross_fitted = [True] * len(matches) if cross_fitted is None else cross_fitted
        ball_rows = [training_ball_rows(match) for match in matches]
        rows, changes, graph_control, extras, match_of = [], [], [], [], []
        for index, held_out in enumerate(matches):
            if not cross_fitted[index]:
                continue
            others = halves_without(matches, index)
            parts = fitted_parts(graph_training, others)
            lqr_weight = lqr.ControlModel().fit(others).weight
            ball = ridge.ControlModel().fit_rows(*joined_rows(ball_rows, index))
            for fields in held_out:
                cutoffs = training_cutoffs(fields, TRAIN_EVERY_S)
                half_changes, half_control = held_out_changes(parts, graph_training.half_rows(fields), fields, cutoffs)
                rows += [(fields, cutoff) for cutoff in cutoffs]
                changes.append(half_changes)
                graph_control.append(half_control)
                extras += [cutoff_extras(history(fields, cutoff), lqr_weight, ball) for cutoff in cutoffs]
                match_of += [index] * len(cutoffs)
            if progress is not None:
                progress.step(f"match {index + 1} forecast by the base models fitted without it")
        changes, graph_control, match_of = np.vstack(changes), np.vstack(graph_control), np.array(match_of)
        first_targets = np.array(
            [knot_targets(fields, cutoff, CONTROL_KNOTS_S[:FIRST_KNOTS]) for fields, cutoff in rows]
        )
        self.stack_weights = fitted_stack_weights(changes, first_targets)
        self.fit_second_stage(rows, changes, extras, graph_control, match_of)

        self.parts |= fitted_parts(graph_training, halves)
        self.parts["ball"] = ridge.ControlModel().fit_rows(*joined_rows(ball_rows))
        self.lqr_weight = lqr.ControlModel().fit(halves).weight
        return self

    def fit_second_stage(
        self, rows: list, changes: np.ndarray, extras: list, graph_control: np.ndarray, match_of: np.ndarray
    ) -> None:
        """Fit the second-stage ridge on the training cutoffs `rows` whose 40 s after the first stage are inside the
        half, each history extended by the stack's forecast from the base models' `changes`; then the blend's weights
        from every match's forecasts by a second stage fitted without it and from graph control's (`graph_control`)."""
        features, targets, first_stage_ends = [], [], []
        for (fields, cutoff), change, extra in zip(rows, changes, extras):
            past = history(fields, cutoff)
            extended = extended_history(past, mixed(change, self.stack_weights), self.possession)
            features.append(second_stage_features(extended, extra)[0])
            first_stage_ends.append(current(extended) - current(past))
            knots = cutoff + FIRST_STAGE_FRAMES + ridge.KNOTS_S * FRAMERATE
            inside = knots[-1] < len(fields["control"])
            targets.append(fields["control"][knots, 0] - current(extended) if inside else np.full(len(knots), np.nan))
        features, targets = np.array(features), np.array(targets)
        learn = np.isfinite(targets).all(axis=1)
        self.parts["second stage"].fit_rows(features[learn], targets[learn])

        second_knots = len(CONTROL_KNOTS_S) - FIRST_KNOTS
        held_out = np.empty((len(rows), second_knots))
        for match in np.unique(match_of):
            chosen = match_of == match
            fitted = ridge.ControlModel().fit_rows(features[learn & ~chosen], targets[learn & ~chosen])
            held_out[chosen] = (fitted.design(features[chosen]) @ fitted.coefficients)[:, :second_knots]
        two_stage = np.array(first_stage_ends)[:, None] + held_out
        later = np.array([knot_targets(fields, cutoff, CONTROL_KNOTS_S[FIRST_KNOTS:]) for fields, cutoff in rows])
        self.blend_weights = blend_weights(two_stage, graph_control[:, FIRST_KNOTS:], later)

    def save(self, submission_dir: PathLike, trained_on: list[str] | None = None) -> None:
        """Write every part's weights to submission_dir/WEIGHTS_FILE, where ControlModel(submission_dir) reads them,
        with the IDs of the matches it was `trained_on` if given (for the submission's record)."""
        weights = {"stack weights": self.stack_weights, "blend weights": self.blend_weights}
        weights["LQR weight"] = np.array(self.lqr_weight)
        for name, part in self.parts.items():
            state = part.weights if isinstance(part, GraphNetwork) else part.state()
            weights |= {f"{name}/{key}": value for key, value in state.items()}
        if trained_on is not None:
            weights["trained_on"] = np.array(sorted(trained_on), dtype=str)
        path = Path(submission_dir) / WEIGHTS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **weights)

    def predict(self, tracking: dict) -> np.ndarray:
        """(1000, 2) the home and away control at every frame of the 40 s after the cutoff, the last frame of
        `tracking`."""
        graph = tracked_only(cutoff_graph(tracking))
        graph_rows = {name: np.array([graph[name]]) for name in ("start", "direction", "home_players")}
        features = ridge_tactical_features(graph["graph"][None], tactical_features.features_at_cutoff(tracking)[None])
        slow = slow_lqr_changes(tracking)[None]
        changes, graph_control = base_changes(
            self.parts, batched([graph]), graph_rows, features, slow, tracking["pitch_bounds"]
        )
        first = mixed(changes[0], self.stack_weights)
        extended = extended_history(tracking, first, self.possession)
        extras = cutoff_extras(tracking, self.lqr_weight, self.parts["ball"])
        second = self.parts["second stage"].design(second_stage_features(extended, extras))
        second = (second @ self.parts["second stage"].coefficients)[0, : len(self.blend_weights)]
        start = current(tracking)
        later = (1 - self.blend_weights) * (current(extended) - start + second)
        later += self.blend_weights * graph_control[0, FIRST_KNOTS:]
        return every_frame(start, CONTROL_KNOTS_S, start + np.r_[first, later])


def halves_without(matches: list[list[dict]], index: int) -> list[dict]:
    """The halves of every match of `matches` (each a list of its halves) but the one at `index`, in order."""
    return [fields for other, match in enumerate(matches) if other != index for fields in match]


def network_training_sets(halves: list[dict], cross_fitted: list[bool] | None = None) -> list[list[dict]]:
    """The halves each graph network that ControlModel.fit(halves, cross_fitted=cross_fitted) trains is trained on:
    all but each cross-fitted match, then all."""
    matches = [halves[first : first + 2] for first in range(0, len(halves), 2)]
    cross_fitted = [True] * len(matches) if cross_fitted is None else cross_fitted
    return [halves_without(matches, index) for index in range(len(matches)) if cross_fitted[index]] + [halves]


def fitted_parts(graph_training, halves: list[dict]) -> dict:
    """Graph positions, graph control (GraphNetwork) and the ridge with tactical features fitted on `halves`, through
    the module graph_training."""
    parts = {name: GraphNetwork(graph_training.trained_network(kind, halves)) for name, kind in NETWORKS.items()}
    training = graph_training.joined_halves([graph_training.half_rows(fields) for fields in halves])
    features = ridge_tactical_features(training["graph"], training["tactical"])
    known = np.isfinite(training["control_targets"]).all(axis=1)
    parts["ridge with tactical features"] = ridge.ControlModel().fit_rows(
        features[known], training["control_targets"][known]
    )
    return parts


def held_out_changes(parts: dict, half_rows: dict, fields: dict, cutoffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """base_changes at `cutoffs` of a half, from its graphs and tactical features in `half_rows`
    (graph_training.half_rows, which holds every training cutoff of the half)."""
    chosen = np.searchsorted(half_rows["cutoff"], cutoffs)
    assert (half_rows["cutoff"][chosen] == cutoffs).all()
    widest = int(half_rows["mask"][chosen].sum(1).max())
    batch = {name: half_rows[name][chosen][:, :widest] for name in ("nodes", "mask", "lqr_change", "slots")}
    batch["graph"] = half_rows["graph"][chosen]
    graph_rows = {name: half_rows[name][chosen] for name in ("start", "direction", "home_players")}
    features = ridge_tactical_features(half_rows["graph"][chosen], half_rows["tactical"][chosen])
    slow = np.array([slow_lqr_changes(history(fields, cutoff)) for cutoff in cutoffs])
    return base_changes(parts, batch, graph_rows, features, slow, fields["pitch_bounds"])


def base_changes(
    parts: dict, batch: dict, graph_rows: dict, features: np.ndarray, slow: np.ndarray, bounds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(cutoffs, BASE_MODELS, FIRST_KNOTS) the change of the home control every base model forecasts 1-10 s after
    each cutoff, and (cutoffs, 40) graph control's at 1-40 s. batch: graph_features.batched graphs; graph_rows: each
    graph's start, direction and home_players; features: the ridge with tactical features'; slow: the slow LQR's
    changes."""
    current = batch["graph"][:, 0] + 0.5
    ridge_tactical = parts["ridge with tactical features"]
    ridge_changes = ridge_tactical.design(features) @ ridge_tactical.coefficients
    correction = parts["graph positions"].forecast(batch["nodes"], batch["mask"], batch["graph"])["nodes"]
    moved = batch["lqr_change"] + correction
    graph_positions = np.array(
        [
            moved_control(
                graph_rows["start"][row],
                batch["slots"][row],
                graph_rows["direction"][row],
                int(graph_rows["home_players"][row]),
                moved[row],
                bounds,
            )
            for row in range(len(moved))
        ]
    )
    graph_control = parts["graph control"].forecast(batch["nodes"], batch["mask"], batch["graph"])["graph"]
    changes = [slow, ridge_changes[:, :FIRST_KNOTS], graph_positions - current[:, None], graph_control[:, :FIRST_KNOTS]]
    return np.stack(changes, axis=1), graph_control


def moved_control(
    start: np.ndarray, slots: np.ndarray, direction: float, home_players: int, change: np.ndarray, bounds: np.ndarray
) -> np.ndarray:
    """(knots,) the home Voronoi control of the players moved by `change` (nodes, knots, 2; turned) from `start`
    (players, 2); `slots` are the nodes' indices among all nodes (-1: padding;
    the ball's is past the players). Players without a node stay off the pitch."""
    players = len(start)
    kept = (slots >= 0) & (slots < players)
    moved = np.full((change.shape[1], players, 2), np.nan)
    moved[:, slots[kept]] = start[slots[kept]][None] + np.moveaxis(change[kept] * direction, 0, 1)
    return home_control(moved[:, :home_players], moved[:, home_players:], bounds)


def slow_lqr_changes(tracking: dict) -> np.ndarray:
    """(FIRST_KNOTS,) the slow LQR's change of the home control 1-10 s after the cutoff, as lqr.ControlModel.predict
    gives it with SLOW_LQR_WEIGHT."""
    target, state, now = lqr.player_state(tracking)
    forecast = lqr.steer(target, state, SLOW_LQR_WEIGHT)[:FIRST_KNOTS]
    forecast = np.where(np.isnan(forecast), now, forecast)
    forecast = np.where(np.isfinite(now[:, :1]), forecast, np.nan)
    home_players = tracking["home"].shape[1]
    controls = home_control(forecast[:, :home_players], forecast[:, home_players:], tracking["pitch_bounds"])
    return controls - current(tracking)


def ridge_tactical_features(graph: np.ndarray, tactical: np.ndarray) -> np.ndarray:
    """(rows, features) the ridge with tactical features' inputs: the control features (the graph features after the
    current control's) and the tactical features."""
    return np.hstack([graph[:, 1:], tactical])


def mixed(changes: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(FIRST_KNOTS,) the stack's change at every knot: the base models' `changes` (BASE_MODELS, knots) mixed."""
    return np.einsum("mk,km->k", changes, weights)


def knot_targets(fields: dict, cutoff: int, knots_s: np.ndarray) -> np.ndarray:
    """(knots,) the change of the home control from `cutoff` to `knots_s` after it; NaN after the half."""
    frames = cutoff + knots_s * FRAMERATE
    later = np.full(len(frames), np.nan)
    inside = frames < len(fields["control"])
    later[inside] = fields["control"][frames[inside], 0]
    return later - current(history(fields, cutoff))


def blend_weights(forecast: np.ndarray, graph_control: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(knots,) graph control's weight at every knot, out of BLEND_GRID, with the lowest mean absolute error of
    (1 - w) forecast + w graph_control against `targets` (all (cutoffs, knots)) where the target is known."""
    weights = np.empty(forecast.shape[1])
    for knot in range(forecast.shape[1]):
        known = np.isfinite(targets[:, knot])
        blends = (1 - BLEND_GRID) * forecast[known, knot, None] + BLEND_GRID * graph_control[known, knot, None]
        weights[knot] = BLEND_GRID[np.abs(blends - targets[known, knot, None]).mean(axis=0).argmin()]
    return weights
