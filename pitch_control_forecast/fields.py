"""What the graph stack's parts compute from the spec's input fields (forecast_specifications.md): the Voronoi control,
kinematics at the cutoff, the control features, the training cutoffs and forecasts at every frame. It goes into the
submission, so it imports nothing from the training code (pipelines.forecast builds the fields from our matches).

Acknowledgements: We used Claude Code to help write these computations (history, training_cutoffs, training_rows,
control_features, home_control, every_frame, end_weights, kinematics_at), and we validated the results by
running the code and checking numerical results."""

import numpy as np
import pandas as pd
from floodlight import XY, Pitch
from floodlight.transforms.filter import savgol_lowpass
from numpy.lib.stride_tricks import sliding_window_view

from kinematics.kinematics import POSITION_WINDOW, SAVGOL_ORDER, kinematics
from pitch_control.pitch_control_models import voronoi_areas

FRAMERATE = 25
FORECAST_FRAMES = 1000  # row 0 is the cutoff + 0.04 s, row 999 the cutoff + 40 s
FRAME_TIMES_S = np.arange(1, FORECAST_FRAMES + 1) / FRAMERATE
PER_FRAME_FIELDS = ("home", "away", "ball", "possession", "active", "control")
CELL_M = 1.0  # Voronoi cells of 1 m, as the pipeline's
EVEN_CONTROL = 0.5
MIN_HISTORY_S = 60  # the first training cutoff of a half
KINEMATICS_FRAMES = 75  # the newest value of `kinematics` depends on the last 49 positions at most; 75 leave a margin
CONTROL_FEATURES = [
    "from half mean",
    "half mean - 0.5",
    "change over 1 s",
    "change over 5 s",
    "home_possession",
    "away_possession",
]


def history(fields: dict, cutoff: int) -> dict:
    """The fields up to and including frame `cutoff`: what a model receives at that cutoff."""
    return {name: value[: cutoff + 1] if name in PER_FRAME_FIELDS else value for name, value in fields.items()}


def training_cutoffs(fields: dict, every_s: int) -> np.ndarray:
    """Cutoff frames of a whole half to train on: every `every_s` s from MIN_HISTORY_S on, with the ball in play and
    the FORECAST_FRAMES after the cutoff inside the half."""
    frames = np.arange(MIN_HISTORY_S * FRAMERATE, len(fields["active"]) - FORECAST_FRAMES, every_s * FRAMERATE)
    return frames[fields["active"][frames]]


def training_rows(halves: list[dict], knots_s: np.ndarray, every_s: int, features_at) -> tuple[np.ndarray, np.ndarray]:
    """(rows, features) and (rows, knots) the features and the change of the home control `knots_s` after each cutoff
    every `every_s` s of whole halves (training_cutoffs), rows without a known change left out. `features_at(fields,
    frames, origins)` gives the features at the origins, indices of a frame every second."""
    features, targets = [], []
    for fields in halves:
        seconds = training_cutoffs(fields, every_s) // FRAMERATE
        per_second = fields["control"][::FRAMERATE, 0]
        features.append(features_at(fields, np.arange(0, len(fields["control"]), FRAMERATE), seconds))
        targets.append(per_second[seconds[:, None] + knots_s] - per_second[seconds, None])
    features, targets = np.vstack(features), np.vstack(targets)
    usable = np.isfinite(targets).all(axis=1)
    return features[usable], targets[usable]


def control_features(fields: dict, frames: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """(origins, CONTROL_FEATURES) the control and possession features at `origins` (indices of `frames`, a frame every
    second of a half up to the last origin), each from the fields up to that frame only."""
    control = pd.Series(fields["control"][frames, 0]).ffill()
    mean = control.expanding().mean()
    possession = fields["possession"][frames]
    table = pd.DataFrame(
        {
            "from half mean": control - mean,
            "half mean - 0.5": mean - EVEN_CONTROL,
            "change over 1 s": control.diff(1),
            "change over 5 s": control.diff(5),
            "home_possession": possession == 1,
            "away_possession": possession == 2,
        }
    )
    return table.iloc[origins].to_numpy(float)


def pitch_from_bounds(bounds: np.ndarray) -> Pitch:
    """The pitch of `pitch_bounds` [x_min, x_max, y_min, y_max], in metres."""
    x_min, x_max, y_min, y_max = bounds
    return Pitch((x_min, x_max), (y_min, y_max), "m", "flexible", x_max - x_min, y_max - y_min, "football")


def home_control(home: np.ndarray, away: np.ndarray, pitch_bounds: np.ndarray) -> np.ndarray:
    """(frames,) the home Voronoi control: the area of the home players' cells over the area of all cells, on cells of
    CELL_M. home, away: (frames, players, 2); players at NaN positions are left out."""
    pitch = pitch_from_bounds(pitch_bounds)
    home_xy, away_xy = (XY(team.reshape(len(team), -1), framerate=FRAMERATE) for team in (home, away))
    areas = voronoi_areas(home_xy, away_xy, pitch, range(len(home)), cell_grid(pitch))
    return np.nansum(areas[:, : home.shape[1]], axis=1) / np.nansum(areas, axis=1)


def cell_grid(pitch: Pitch) -> tuple[int, int]:
    """Cells along x and y of about CELL_M metres that tile the pitch, as pipelines.match_tables.cell_grid."""
    return int(np.ceil(np.ptp(pitch.xlim) / CELL_M)), int(np.ceil(np.ptp(pitch.ylim) / CELL_M))


def current_control(control: np.ndarray) -> float:
    """The last known home control of a history (control: (frames, 2)); EVEN_CONTROL if none is known."""
    known = control[np.isfinite(control[:, 0]), 0]
    return float(known[-1]) if len(known) else EVEN_CONTROL


def every_frame(current: float, knots_s: np.ndarray, knot_controls: np.ndarray) -> np.ndarray:
    """(FORECAST_FRAMES, 2) the home and away control at every forecast frame: straight lines from the control at the
    cutoff through the forecasts `knot_controls` at `knots_s` seconds after it, within [0, 1]."""
    home = np.clip(np.interp(FRAME_TIMES_S, np.r_[0, knots_s], np.r_[current, knot_controls]), 0, 1)
    return np.column_stack([home, 1 - home])


def end_weights() -> dict[str, np.ndarray]:
    """(KINEMATICS_FRAMES,) weights that turn a coordinate's last KINEMATICS_FRAMES positions into its smoothed
    position, velocity and acceleration at the newest of them, as `kinematics` gives them when the positions end
    there: no look-ahead."""
    impulses = np.zeros((KINEMATICS_FRAMES, KINEMATICS_FRAMES, 2))
    impulses[:, :, 0] = np.eye(KINEMATICS_FRAMES)  # entity j is at x = 1 in frame j and at 0 otherwise
    xy = XY(impulses.reshape(KINEMATICS_FRAMES, -1), framerate=FRAMERATE)
    velocity, acceleration = kinematics(xy)
    smoothed = savgol_lowpass(xy, POSITION_WINDOW, SAVGOL_ORDER, remove_short_seqs=True).xy.reshape(impulses.shape)
    return {"position": smoothed[-1, :, 0], "velocity": velocity[-1, :, 0], "acceleration": acceleration[-1, :, 0]}


END_WEIGHTS = end_weights()


def kinematics_at(positions: np.ndarray, frames: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(len(frames), players, 2) the weighted sum (END_WEIGHTS) of every player's KINEMATICS_FRAMES positions up to
    each frame; NaN where one of them is missing, and in the first KINEMATICS_FRAMES - 1 frames."""
    frames = np.asarray(frames)
    values = np.full((len(frames), *positions.shape[1:]), np.nan)
    late = frames >= KINEMATICS_FRAMES - 1
    windows = sliding_window_view(positions, KINEMATICS_FRAMES, axis=0)  # window i holds frames i ... i + 74
    values[late] = windows[frames[late] - KINEMATICS_FRAMES + 1] @ weights
    return values
