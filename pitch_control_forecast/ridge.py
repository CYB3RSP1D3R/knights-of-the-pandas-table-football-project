"""Ridge regression control model: forecasts the change of the home Voronoi control 1 to 40 s after the cutoff from the
control so far and possession (CONTROL_FEATURES), all knots at once. Fitted and applied with numpy only."""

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
WEIGHTS_FILE = "ridge.npz"  # in the folder given: the submission's top level, as the grader expects


class ControlModel:
    """A linear regression of the control's change at every knot on the standardised features (a missing feature
    takes its training mean), with a ridge penalty on every coefficient but the intercept."""

    def __init__(self, submission_dir: PathLike | None = None):
        """An unfitted model; or, given `submission_dir`, the one `save` wrote there."""
        self.mean = self.scale = self.coefficients = None  # (features,), (features,), (1 + features, knots)
        if submission_dir is not None:
            with np.load(Path(submission_dir) / WEIGHTS_FILE, allow_pickle=False) as weights:
                self.mean, self.scale, self.coefficients = weights["mean"], weights["scale"], weights["coefficients"]

    def fit(self, halves: list[dict]) -> Self:
        """Fit on cutoffs every TRAIN_EVERY_S s of whole halves (fields as pipelines.forecast.match_fields gives
        them)."""
        features, targets = training_rows(halves, KNOTS_S, TRAIN_EVERY_S, control_features)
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

    def save(self, submission_dir: PathLike) -> None:
        """Write the fitted weights to submission_dir/WEIGHTS_FILE, where ControlModel(submission_dir) reads them."""
        path = Path(submission_dir) / WEIGHTS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, scale=self.scale, coefficients=self.coefficients)

    def predict(self, tracking: dict) -> np.ndarray:
        """(1000, 2) the home and away control at every frame of the 40 s after the cutoff, the last frame of
        `tracking`."""
        cutoff = len(tracking["control"]) - 1
        frames = np.arange(cutoff % FRAMERATE, cutoff + 1, FRAMERATE)  # once a second, the last one at the cutoff
        features = control_features(tracking, frames, np.array([len(frames) - 1]))
        current = current_control(tracking["control"])
        return every_frame(current, KNOTS_S, current + (self.design(features) @ self.coefficients)[0])
