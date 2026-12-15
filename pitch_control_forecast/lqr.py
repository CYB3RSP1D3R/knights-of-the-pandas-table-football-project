"""LQR control model: steers every player from their smoothed position and velocity at the cutoff towards their usual
position, and forecasts the home Voronoi control of where the players get to. In the graph stack, a slow LQR is one of
the base models, graph positions corrects an LQR's changes of position, and the second stage reads the teams' shape
from the positions of the LQR whose weight `fit` chooses.

Acknowledgements: We used Claude Code to help write the LQR (ControlModel, player_state, team_state, transitions,
steer), and we validated the results by running the model and by running on the data data."""

import json
from functools import cache
from os import PathLike
from pathlib import Path
from typing import Self

import numpy as np
from scipy.linalg import solve_discrete_are

from pitch_control_forecast.fields import (
    END_WEIGHTS,
    FRAMERATE,
    current_control,
    every_frame,
    history,
    home_control,
    kinematics_at,
    training_cutoffs,
)

KNOTS_S = np.arange(1, 41)  # forecast once a second; every_frame fills the frames between
WEIGHTS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)  # tried by fit: cost of 1 m² of position error against 1 (m/s²)², per frame
FIT_EVERY_S = 5
DEFAULT_WEIGHT = 1e-4  # the weight of an unfitted model: the one fit chose on all our matches
WEIGHTS_FILE = "lqr.json"  # in the folder given to save, where ControlModel(folder) reads it
MIN_HISTORY_S = 300  # seconds a player needs in the half for a usual position; before that, they aim where they are


class ControlModel:
    """Each axis of a player is a double integrator whose control is the acceleration; the linear-quadratic regulator
    (LQR) picks the acceleration that minimises weight × position error² + acceleration², summed over time, with the
    error measured from the player's usual position (their mean over the half so far). The velocity at the cutoff
    shapes the first seconds, the usual position the later ones, and the weight how fast the player returns."""

    def __init__(self, submission_dir: PathLike | None = None):
        """An unfitted model, with DEFAULT_WEIGHT; or, given `submission_dir`, the one `save` wrote there."""
        self.weight = DEFAULT_WEIGHT
        if submission_dir is not None:
            self.weight = json.loads((Path(submission_dir) / WEIGHTS_FILE).read_text())["weight"]

    def fit(self, halves: list[dict]) -> Self:
        """Choose the weight out of WEIGHTS with the lowest mean position error at KNOTS_S, over cutoffs every
        FIT_EVERY_S s of whole halves (fields as pipelines.forecast.match_fields gives them)."""
        errors = {weight: [] for weight in WEIGHTS}
        for fields in halves:
            positions = np.concatenate([fields["home"], fields["away"]], axis=1)
            for cutoff in training_cutoffs(fields, FIT_EVERY_S):
                target, state, _ = player_state(history(fields, cutoff))
                actual = positions[cutoff + KNOTS_S * FRAMERATE]
                for weight, weight_errors in errors.items():
                    error = np.linalg.norm(steer(target, state, weight) - actual, axis=-1)
                    weight_errors.append(error[np.isfinite(error)])
        self.weight = min(WEIGHTS, key=lambda weight: np.concatenate(errors[weight]).mean())
        return self

    @classmethod
    def from_state(cls, state: dict) -> Self:
        """A model of this class with the weights `state` holds, as `state` returns them."""
        model = cls()
        model.weight = state["weight"]
        return model

    def state(self) -> dict:
        """The fitted weights, for a model that keeps its parts' weights in one file (from_state reads them)."""
        return {"weight": self.weight}

    def save(self, submission_dir: PathLike) -> None:
        """Write the fitted weight to submission_dir/WEIGHTS_FILE, where ControlModel(submission_dir) reads it."""
        path = Path(submission_dir) / WEIGHTS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"weight": self.weight}) + "\n")

    def predict(self, tracking: dict) -> np.ndarray:
        """(1000, 2) the home and away control at every frame of the 40 s after the cutoff, the last frame of
        `tracking`. A player without a forecast stays where they are; players off the pitch now stay off."""
        target, state, now = player_state(tracking)
        forecast = steer(target, state, self.weight)  # (knots, players, 2)
        forecast = np.where(np.isnan(forecast), now, forecast)
        forecast = np.where(np.isfinite(now[:, :1]), forecast, np.nan)
        home_players = tracking["home"].shape[1]
        knot_controls = home_control(forecast[:, :home_players], forecast[:, home_players:], tracking["pitch_bounds"])
        return every_frame(current_control(tracking["control"]), KNOTS_S, knot_controls)


def player_state(tracking: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every player's target, state and position at the cutoff (team_state), home players first."""
    teams = [team_state(tracking[side]) for side in ("home", "away")]
    return tuple(np.concatenate(values) for values in zip(*teams))


def team_state(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The target, state and position at the cutoff (the last frame of `positions`, (frames, players, 2)) of every
    player of a team, each (players, ...): the target is the usual position (or the smoothed position without one),
    the state the smoothed position's offset from it and the velocity, both from `kinematics` at the cutoff."""
    cutoff = len(positions) - 1
    samples = positions[cutoff % FRAMERATE :: FRAMERATE]  # once a second, the last one at the cutoff
    tracked = np.isfinite(samples[..., :1])
    seconds = tracked.sum(axis=0)
    usual = np.where(tracked, samples, 0.0).sum(axis=0) / np.maximum(seconds, 1)
    usual = np.where(seconds >= MIN_HISTORY_S, usual, np.nan)
    smoothed = kinematics_at(positions, [cutoff], END_WEIGHTS["position"])[0]
    velocity = kinematics_at(positions, [cutoff], END_WEIGHTS["velocity"])[0]
    target = np.where(np.isfinite(usual), usual, smoothed)
    return target, np.stack([smoothed - target, velocity], axis=-1), positions[cutoff]


@cache
def transitions(weight: float) -> np.ndarray:
    """(knots, 2, 2) the matrices that move one axis's (offset, velocity) from the cutoff to each of KNOTS_S under
    the LQR with `weight`."""
    dt = 1 / FRAMERATE
    dynamics = np.array([[1, dt], [0, 1]])
    control = np.array([[dt**2 / 2], [dt]])
    cost_to_go = solve_discrete_are(dynamics, control, np.diag([weight, 0.0]), np.eye(1))
    gain = np.linalg.solve(np.eye(1) + control.T @ cost_to_go @ control, control.T @ cost_to_go @ dynamics)
    one_frame = dynamics - control @ gain
    return np.stack([np.linalg.matrix_power(one_frame, knot * FRAMERATE) for knot in KNOTS_S])


def steer(target: np.ndarray, state: np.ndarray, weight: float) -> np.ndarray:
    """(knots, players, 2) the positions at KNOTS_S of the players steered from `state` (player_state)."""
    future = np.stack([state @ step.T for step in transitions(weight)])
    return target + future[..., 0]
