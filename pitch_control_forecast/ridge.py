"""Ridge regression control model: forecasts the change of the home Voronoi control 1 to 40 s after the cutoff from the
control so far and possession (CONTROL_FEATURES), all knots at once. Fitted and applied with numpy only. The graph
stack fits the same regression on rows of its own (fit_rows) three times: the ridge with tactical features, the ball
model and the second stage.

Acknowledgements: We used Claude Code to help write the ridge regression (ControlModel, features_at_cutoff), and we
validated the results by running the model and by running on the data data."""

from os import PathLike
from pathlib import Path
from typing import Self

import numpy as np

from pitch_control_forecast.fields import (
    FRAMERATE,
    control_features,
    current_control,
    every_frame,
    training_rows,
)

KNOTS_S = np.arange(1, 41)  # forecast once a second; every_frame fills the frames between
PENALTY = 1.0  # on standardised features; with tens of thousands of rows it barely shrinks anything
TRAIN_EVERY_S = 1
WEIGHTS_FILE = "ridge.npz"  # in the folder given to save, where ControlModel(folder) reads it


class ControlModel:
    """A linear regression of the control's change at every knot on the standardised features (a missing feature
    takes its training mean), with a ridge penalty on every coefficient but the intercept."""

    weights_file = WEIGHTS_FILE

    def __init__(self, submission_dir: PathLike | None = None):
        """An unfitted model; or, given `submission_dir`, the one `save` wrote there."""
        self.mean = self.scale = self.coefficients = None  # (features,), (features,), (1 + features, knots)
        if submission_dir is not None:
            with np.load(Path(submission_dir) / self.weights_file, allow_pickle=False) as weights:
                self.mean, self.scale, self.coefficients = weights["mean"], weights["scale"], weights["coefficients"]

    def fit(self, halves: list[dict]) -> Self:
        """Fit on cutoffs every TRAIN_EVERY_S s of whole halves (fields as pipelines.forecast.match_fields gives
        them)."""
        return self.fit_rows(*training_rows(halves, KNOTS_S, TRAIN_EVERY_S, control_features))

    def fit_rows(self, features: np.ndarray, targets: np.ndarray) -> Self:
        """Fit on (rows, features) features and (rows, knots) targets, the change of what is forecast from the cutoff
        to every knot."""
        self.mean = np.nanmean(features, axis=0)
        filled = np.where(np.isnan(features), self.mean, features)
        self.scale = filled.std(axis=0)
        self.scale[self.scale == 0] = 1.0  # a constant feature stays 0 once standardised
        design = self.design(features)
        penalty = PENALTY * np.eye(design.shape[1])
        penalty[0, 0] = 0.0  # the intercept is not shrunk
        self.coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        return self

    def design(self, features: np.ndarray) -> np.ndarray:
        """(rows, 1 + features) a column of ones, then the features standardised, a missing one as its mean."""
        standardised = (np.where(np.isnan(features), self.mean, features) - self.mean) / self.scale
        return np.column_stack([np.ones(len(features)), standardised])

    @classmethod
    def from_state(cls, state: dict) -> Self:
        """A model of this class with the weights `state` holds, as `state` returns them."""
        model = cls()
        model.mean, model.scale, model.coefficients = state["mean"], state["scale"], state["coefficients"]
        return model

    def state(self) -> dict:
        """The fitted weights, for a model that keeps its parts' weights in one file (from_state reads them)."""
        return {"mean": self.mean, "scale": self.scale, "coefficients": self.coefficients}

    def save(self, submission_dir: PathLike) -> None:
        """Write the fitted weights to submission_dir/weights_file, where ControlModel(submission_dir) reads them."""
        path = Path(submission_dir) / self.weights_file
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, scale=self.scale, coefficients=self.coefficients)

    def predict(self, tracking: dict) -> np.ndarray:
        """(1000, 2) the home and away control at every frame of the 40 s after the cutoff, the last frame of
        `tracking`."""
        current = current_control(tracking["control"])
        change = (self.design(features_at_cutoff(tracking)) @ self.coefficients)[0]
        return every_frame(current, KNOTS_S, current + change)


def features_at_cutoff(tracking: dict) -> np.ndarray:
    """(1, CONTROL_FEATURES) the features at the last frame of `tracking`, from a frame every second up to it."""
    cutoff = len(tracking["control"]) - 1
    frames = np.arange(cutoff % FRAMERATE, cutoff + 1, FRAMERATE)
    return control_features(tracking, frames, np.array([len(frames) - 1]))
