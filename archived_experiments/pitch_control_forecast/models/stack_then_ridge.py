"""The control model chosen in archived_experiments/pitch_control_forecast/control_stacking.ipynb: a stack for the
first 10 s after the cutoff, then a second-stage ridge for the 30 s after. Replaced by the graph stack
(pitch_control_forecast/graph_stack.py); its weights, and the trees', the LQR's and the ridge's, are in weights/.

- First stage: hold, the LQR, the ridge, the trees and a slower LQR (BASE_MODELS), mixed at every second 1-10 s after
  the cutoff with weights of their own (each >= 0, summing to 1), fitted on the mean absolute error of forecasts the
  base models made of matches they were not fitted on.
- Second stage: a ridge on the history extended by the first stage's forecast and the possession model's
  (possession_forecast), with the ball at the cutoff, a linear forecast of the ball 5 and 10 s later, and the teams'
  mean x and spread 10 s later from the players' positions the LQR forecasts (positions.py); see second_stage.py."""

import pickle
from os import PathLike
from pathlib import Path
from typing import Self

import numpy as np

from archived_experiments.pitch_control_forecast.models import trees
from pitch_control_forecast import lqr, ridge
from pitch_control_forecast.fields import FORECAST_FRAMES, FRAMERATE, every_frame, history, training_cutoffs
from pitch_control_forecast.second_stage import (
    FIRST_KNOTS_S,
    FIRST_STAGE_FRAMES,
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

BASE_MODELS = ["hold", "LQR", "ridge", "trees", "LQR slow"]
WEIGHTS_FILE = "stack_then_ridge.pkl"  # every part's weights in one file


class SlowLQR(lqr.ControlModel):
    """lqr.ControlModel with its weight fixed at SLOW_LQR_WEIGHT: the players return to their usual positions more
    slowly. Nothing to fit or save."""

    def __init__(self, submission_dir: PathLike | None = None):
        self.weight = SLOW_LQR_WEIGHT

    def fit(self, halves: list[dict]) -> Self:
        return self

    def save(self, submission_dir: PathLike) -> None:
        pass


class ControlModel:
    """The stack of BASE_MODELS for the first FIRST_STAGE_FRAMES forecast frames, then the second-stage ridge."""

    def __init__(self, submission_dir: PathLike | None = None):
        """An unfitted model; or, given `submission_dir`, the one `save` wrote to its WEIGHTS_FILE. That file is a
        pickle, so load only files we wrote ourselves (a pickle can run code), with the same scikit-learn. The
        possession model's weights come from submission_dir or, if they are not there, from possession_forecast/."""
        state = None
        if submission_dir is not None:
            with open(Path(submission_dir) / WEIGHTS_FILE, "rb") as file:
                state = pickle.load(file)

        def part(name: str, model_class: type):
            """The part `name`: unfitted, or built by its class from its weights in `state`."""
            return model_class() if state is None else model_class.from_state(state[name])

        self.lqr = part("lqr", lqr.ControlModel)
        self.ridge = part("ridge", ridge.ControlModel)
        self.trees = part("trees", trees.ControlModel)
        self.ball = part("ball", ridge.ControlModel)  # the ball's change BALL_AHEAD_S after the cutoff, BALL_FEATURES
        self.second_stage = part("second_stage", ridge.ControlModel)  # on the extended history and cutoff_extras
        self.stack_weights = None if state is None else state["stack_weights"]  # (FIRST_KNOTS_S, BASE_MODELS)
        self.possession = possession_model(submission_dir)

    def fit(self, halves: list[dict]) -> Self:
        """Fit on cutoffs every TRAIN_EVERY_S s of whole halves (fields as pipelines.forecast.match_fields gives them),
        two halves per match in order, as pipelines.forecast passes them. The base models and the ball forecast are
        fitted without each match to forecast its cutoffs, which the stack's weights and the second stage learn
        from; then all of them are fitted on every half."""
        matches = [halves[first : first + 2] for first in range(0, len(halves), 2)]
        ball_rows = [training_ball_rows(match) for match in matches]
        rows, changes, first_targets, extras = [], [], [], []  # rows: (fields, cutoff) of every training cutoff
        for index, held_out in enumerate(matches):
            others = [fields for other, match in enumerate(matches) if other != index for fields in match]
            base = [lqr.ControlModel().fit(others), ridge.ControlModel().fit(others), trees.ControlModel().fit(others)]
            ball = ridge.ControlModel().fit_rows(*joined_rows(ball_rows, index))
            for fields in held_out:
                for cutoff in training_cutoffs(fields, TRAIN_EVERY_S):
                    past = history(fields, cutoff)
                    rows.append((fields, cutoff))
                    changes.append(base_changes(past, [*base, SlowLQR()]))
                    first_targets.append(fields["control"][cutoff + FIRST_KNOTS_S * FRAMERATE, 0] - current(past))
                    extras.append(cutoff_extras(past, base[0].weight, ball))
        self.stack_weights = fitted_stack_weights(np.array(changes), np.array(first_targets))
        self.fit_second_stage(rows, changes, extras)
        for model in (self.lqr, self.ridge, self.trees):
            model.fit(halves)
        self.ball.fit_rows(*joined_rows(ball_rows))
        return self

    def fit_second_stage(self, rows: list[tuple], changes: list[np.ndarray], extras: list[np.ndarray]) -> None:
        """Fit the second-stage ridge on the training cutoffs `rows` whose 40 s after the first stage are inside the
        half, each history extended by the stack's forecast from the base models' `changes`."""
        features, targets = [], []
        for (fields, cutoff), change, extra in zip(rows, changes, extras):
            knots = cutoff + FIRST_STAGE_FRAMES + ridge.KNOTS_S * FRAMERATE
            if knots[-1] >= len(fields["control"]):
                continue
            extended = self.extended_history(history(fields, cutoff), change)
            features.append(second_stage_features(extended, extra)[0])
            targets.append(fields["control"][knots, 0] - current(extended))
        features, targets = np.array(features), np.array(targets)
        usable = np.isfinite(targets).all(axis=1)
        self.second_stage.fit_rows(features[usable], targets[usable])

    def save(self, submission_dir: PathLike) -> None:
        """Write every part's weights to submission_dir/WEIGHTS_FILE, where ControlModel(submission_dir) reads them."""
        state = {
            "lqr": self.lqr.state(),
            "ridge": self.ridge.state(),
            "trees": self.trees.state(),
            "ball": self.ball.state(),
            "second_stage": self.second_stage.state(),
            "stack_weights": self.stack_weights,
        }
        path = Path(submission_dir) / WEIGHTS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(state, file)

    def predict(self, tracking: dict) -> np.ndarray:
        """(1000, 2) the home and away control at every frame of the 40 s after the cutoff, the last frame of
        `tracking`: the stack's for the first FIRST_STAGE_FRAMES frames, then the second stage's."""
        extended = self.extended_history(tracking, base_changes(tracking, self.base_models()))
        features = second_stage_features(extended, cutoff_extras(tracking, self.lqr.weight, self.ball))
        end = current(extended)
        change = (self.second_stage.design(features) @ self.second_stage.coefficients)[0]
        later = every_frame(end, ridge.KNOTS_S, end + change)[: FORECAST_FRAMES - FIRST_STAGE_FRAMES]
        return np.vstack([extended["control"][-FIRST_STAGE_FRAMES:], later])

    def base_models(self) -> list:
        """The fitted base models after hold, in the order of BASE_MODELS."""
        return [self.lqr, self.ridge, self.trees, SlowLQR()]

    def extended_history(self, tracking: dict, changes: np.ndarray) -> dict:
        """The control and possession of `tracking` followed by the first FIRST_STAGE_FRAMES frames of the stack's
        forecast (from the base models' `changes`) and of the possession model's."""
        return extended_history(tracking, np.einsum("mk,km->k", changes, self.stack_weights), self.possession)


def base_changes(tracking: dict, models: list) -> np.ndarray:
    """(BASE_MODELS, FIRST_KNOTS_S) the change of the home control every base model forecasts 1-10 s after the
    cutoff: hold's none, then that of each of `models`."""
    rows = FIRST_KNOTS_S * FRAMERATE - 1  # forecast row of each knot
    start = current(tracking)
    return np.vstack([np.zeros(len(FIRST_KNOTS_S)), *(model.predict(tracking)[rows, 0] - start for model in models)])
