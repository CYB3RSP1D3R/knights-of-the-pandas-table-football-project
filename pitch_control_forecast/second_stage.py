"""The graph stack's two stages: the stack's weights over the base models at 1-10 s after the cutoff, and the
second-stage ridge's inputs for the 30 s after: the history extended by the first stage's forecast and the possession
model's (possession_forecast), with the ball at the cutoff, a linear forecast of the ball 5 and 10 s later, and the
teams' mean x and spread 10 s later from the players' positions the LQR forecasts (positions.py).

Acknowledgements: We used Claude Code to help write the stack's weights (softmax_weights, fitted_stack_weights) and the
second stage's inputs (extended_history, cutoff_extras, second_stage_features, training_ball_rows, possession_model),
and we validated the results by running the model and by running on the data data."""

from os import PathLike
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from pitch_control_forecast import ridge
from pitch_control_forecast.fields import FRAMERATE, current_control, every_frame, history, training_cutoffs
from pitch_control_forecast.positions import ball_features, home_direction, lqr_team_shape
from possession_forecast.forecast_model import WEIGHTS_FILE as POSSESSION_WEIGHTS_FILE
from possession_forecast.forecast_model import ForecastModel

FIRST_KNOTS_S = np.arange(1, 11)  # the first stage's forecasts; every_frame fills the frames between
FIRST_STAGE_FRAMES = FIRST_KNOTS_S[-1] * FRAMERATE
TRAIN_EVERY_S = 5  # every training cutoff needs every base model's forecast and the possession model's
SLOW_LQR_WEIGHT = 1e-5
BALL_AHEAD_S = np.array([5, 10])
POSSESSION_FOLDER = Path("possession_forecast")  # its weights in the repository; the submission's at its top level


def current(tracking: dict) -> float:
    """The last known home control of a history."""
    return current_control(tracking["control"])


def extended_history(tracking: dict, first_change: np.ndarray, possession_forecast: ForecastModel) -> dict:
    """The control and possession of `tracking` followed by the first FIRST_STAGE_FRAMES frames of the first stage's
    forecast (its change `first_change` at FIRST_KNOTS_S) and of `possession_forecast`'s."""
    start = current(tracking)
    first_stage = every_frame(start, FIRST_KNOTS_S, start + first_change)[:FIRST_STAGE_FRAMES]
    possession = possession_forecast.predict(tracking)
    if possession_forecast.last_error is not None:
        raise RuntimeError(f"the possession model could not read the history: {possession_forecast.last_error}")
    return {
        "control": np.vstack([tracking["control"], first_stage]),
        "possession": np.concatenate([tracking["possession"], possession[:FIRST_STAGE_FRAMES]]),
    }


def softmax_weights(logits: np.ndarray) -> np.ndarray:
    """(base models,) weights >= 0 summing to 1 from one logit per base model after the first, the first's being
    0."""
    full = np.r_[0.0, logits]
    full = np.exp(full - full.max())
    return full / full.sum()


def fitted_stack_weights(changes: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(knots, base models) the weights at each knot with the lowest mean absolute error of the mixed
    `changes` (cutoffs, BASE_MODELS, knots) against `targets` (cutoffs, knots); Powell's method, as the absolute error
    has no gradient everywhere."""
    weights = np.empty((changes.shape[2], changes.shape[1]))
    for knot in range(changes.shape[2]):
        known = np.isfinite(targets[:, knot])
        forecasts, actual = changes[known, :, knot], targets[known, knot]

        def error(logits: np.ndarray) -> float:
            return np.abs(forecasts @ softmax_weights(logits) - actual).mean()

        weights[knot] = softmax_weights(minimize(error, np.zeros(forecasts.shape[1] - 1), method="Powell").x)
    return weights


def cutoff_extras(tracking: dict, lqr_weight: float, ball: ridge.ControlModel) -> np.ndarray:
    """(8,) what the second stage knows besides the extended history: the ball's x and its change over the last 5 s
    at the cutoff, its x 10 s later as `ball` forecasts it and the change from 5 to 10 s, and the teams' mean x and
    spread 10 s later from the LQR with `lqr_weight`; along the pitch towards the goal the home team attacks."""
    direction = home_direction(tracking)
    now = ball_features(tracking, direction)
    later = now[0] + (ball.design(now[None]) @ ball.coefficients)[0]  # the ball's x BALL_AHEAD_S after the cutoff
    teams = lqr_team_shape(tracking, lqr_weight, direction, FIRST_KNOTS_S[-1])
    return np.r_[now[0], now[4], later[1], later[1] - later[0], teams]


def second_stage_features(extended: dict, extras: np.ndarray) -> np.ndarray:
    """(1, features) the ridge's features at the end of the extended history, then the cutoff_extras."""
    return np.hstack([ridge.features_at_cutoff(extended), extras[None]])


def training_ball_rows(halves: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The BALL_FEATURES and the ball's change along the pitch BALL_AHEAD_S later at the training cutoffs of `halves`
    (every TRAIN_EVERY_S s), rows without a known change left out."""
    features, targets = [], []
    for fields in halves:
        for cutoff in training_cutoffs(fields, TRAIN_EVERY_S):
            past = history(fields, cutoff)
            direction = home_direction(past)
            now = ball_features(past, direction)
            features.append(now)
            targets.append(fields["ball"][cutoff + BALL_AHEAD_S * FRAMERATE, 0] * direction - now[0])
    features, targets = np.array(features), np.array(targets)
    usable = np.isfinite(targets).all(axis=1)
    return features[usable], targets[usable]


def joined_rows(rows: list[tuple], left_out: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The features and targets of every match's `rows` but the one at index `left_out`, stacked."""
    kept = [match_rows for index, match_rows in enumerate(rows) if index != left_out]
    return np.vstack([features for features, _ in kept]), np.vstack([targets for _, targets in kept])


def possession_model(submission_dir: PathLike | None) -> ForecastModel:
    """The possession model, with its weights from submission_dir or, if they are not there, from POSSESSION_FOLDER."""
    folder = POSSESSION_FOLDER
    if submission_dir is not None and (Path(submission_dir) / POSSESSION_WEIGHTS_FILE).exists():
        folder = Path(submission_dir)
    model = ForecastModel(folder)
    if model.weights is None:
        raise FileNotFoundError(f"no {POSSESSION_WEIGHTS_FILE} in {submission_dir} or {POSSESSION_FOLDER}")
    return model
