"""Gradient-boosted trees control model: forecasts the change of the home Voronoi control 1 to 40 s after the cutoff
from the control so far, possession (CONTROL_FEATURES), and each team's mean speed and acceleration at the cutoff."""

import pickle
from os import PathLike
from pathlib import Path
from typing import Self

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from pitch_control_forecast.fields import (
    END_WEIGHTS,
    FRAMERATE,
    control_features,
    current_control,
    every_frame,
    kinematics_at,
    training_rows,
)

KNOTS_S = np.array([1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40])  # one tree model each; every_frame fills the rest
MOTION_FEATURES = ["home_speed", "away_speed", "home_acceleration", "away_acceleration"]
MAX_ITERATIONS = 300
TRAIN_EVERY_S = 1
WEIGHTS_FILE = "trees.pkl"  # in the folder given: the submission's top level, as the grader expects


class ControlModel:
    """One gradient-boosted tree model per knot of KNOTS_S, trained on the absolute error (the spec's metric); 10% of
    the training rows, drawn at random, stop the boosting. Missing features are allowed."""

    def __init__(self, submission_dir: PathLike | None = None):
        """An unfitted model; or, given `submission_dir`, the tree models that `save` wrote there (a pickle: load
        only files we wrote ourselves, as a pickle can run code; it needs the same scikit-learn)."""
        self.models: list[HistGradientBoostingRegressor] = []  # one per knot
        if submission_dir is not None:
            with open(Path(submission_dir) / WEIGHTS_FILE, "rb") as file:
                self.models = pickle.load(file)

    def fit(self, halves: list[dict]) -> Self:
        """Train on cutoffs every TRAIN_EVERY_S s of whole halves (fields as pipelines.forecast.match_fields gives
        them)."""
        features, targets = training_rows(halves, KNOTS_S, TRAIN_EVERY_S, origin_features)
        self.models = [
            HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=MAX_ITERATIONS, early_stopping=True, random_state=0
            ).fit(features, knot_targets)
            for knot_targets in targets.T
        ]
        return self

    @classmethod
    def from_state(cls, state: dict) -> Self:
        """A model of this class with the tree models `state` holds, as `state` returns them."""
        model = cls()
        model.models = state["models"]
        return model

    def state(self) -> dict:
        """The fitted tree models, for a model that keeps its parts' weights in one file (from_state reads them)."""
        return {"models": self.models}

    def save(self, submission_dir: PathLike) -> None:
        """Write the fitted tree models to submission_dir/WEIGHTS_FILE, where ControlModel(submission_dir) reads
        them."""
        path = Path(submission_dir) / WEIGHTS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump(self.models, file)

    def predict(self, tracking: dict) -> np.ndarray:
        """(1000, 2) the home and away control at every frame of the 40 s after the cutoff, the last frame of
        `tracking`."""
        cutoff = len(tracking["control"]) - 1
        frames = np.arange(cutoff % FRAMERATE, cutoff + 1, FRAMERATE)  # once a second, the last one at the cutoff
        features = origin_features(tracking, frames, np.array([len(frames) - 1]))
        current = current_control(tracking["control"])
        changes = np.array([model.predict(features)[0] for model in self.models])
        return every_frame(current, KNOTS_S, current + changes)


def origin_features(fields: dict, frames: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """(origins, features) the features at `origins` (indices of `frames`, a frame every second of a half up to the
    last origin), each from the fields up to that frame only: CONTROL_FEATURES, then MOTION_FEATURES."""
    motion = [team_motion(fields[side], frames[origins]) for side in ("home", "away")]
    speeds, accelerations = zip(*motion)
    return np.column_stack([control_features(fields, frames, origins), *speeds, *accelerations])


def team_motion(positions: np.ndarray, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frames,) the team's mean speed and mean speed change (the acceleration along the velocity) over its players on
    the pitch, from `kinematics` at each frame (END_WEIGHTS); NaN without a tracked player."""
    velocity = kinematics_at(positions, frames, END_WEIGHTS["velocity"])
    acceleration = kinematics_at(positions, frames, END_WEIGHTS["acceleration"])
    speed = np.linalg.norm(velocity, axis=-1)
    speed_change = (acceleration * velocity).sum(axis=-1) / np.maximum(speed, 1e-9)  # 0 when standing still
    return team_mean(speed), team_mean(speed_change)


def team_mean(values: np.ndarray) -> np.ndarray:
    """(frames,) the mean of (frames, players) over the players with a value; NaN where none has one."""
    known = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        return np.where(known, values, 0.0).sum(axis=1) / known.sum(axis=1)
