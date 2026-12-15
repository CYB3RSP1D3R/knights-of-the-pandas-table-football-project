"""Shot and foul decisions for the 30 s after a cutoff (task 3 of forecast_specifications.md).

Acknowledgements: Madi used ChatGPT to help with building the model in the training notebook, and
validated the results by running on the public data. Stanislav used Claude Code to help with converting
the notebook's features into this numpy-only module, and validated the results by running on the public data.

The shot decision comes from the model of the training notebook,
archived_experiments/shots_prediction/Team_Tech2_Shots_Final_Handoff.ipynb: a logistic regression on the ball, its
carrier and the pitch control at the cutoff, fitted on our six matches and applied here with numpy only (the grader
installs nothing else). Its features are recomputed from the spec's input with the notebook's definitions. What the
input does not hold is replaced as follows:
- half: from the DFL frame number, which starts at SECOND_HALF_FIRST_FRAME in the second half;
- attacking direction: the team whose players stood further left on average over the history attacks to the right;
- goalkeepers, which the pitch control leaves out: the player of each team deepest on average over the history;
- carrier's role: CARRIER_ROLE, as the input has no position codes; in training it meant no carrier within 2.5 m of
  the ball, or a substitute without a position code;
- ball height: missing, so the model fills in its training median, as for any missing feature.
Fouls are not modelled: the foul decision is always FOUL_DECISION.
"""

import json
from os import PathLike
from pathlib import Path

import numpy as np

WEIGHTS_FILE = "shot_model_numpy.npz"  # in the folder given: the submission's top level, as the grader expects
# A decision earns 3 points if right, -1 if wrong and 0 if abstaining (2): "no foul" earns the most on average while
# fouls follow fewer than half of the windows (15.5% of our training cutoffs).
FOUL_DECISION = 0
FRAMERATE = 25
FRAME_S = 1 / FRAMERATE
HALF_LENGTH_M, HALF_WIDTH_M = 52.5, 34.0
SECOND_HALF_FIRST_FRAME = 100000  # DFL frame numbers start at 10000 in the first half and at 100000 in the second
FIRST_CUTOFF_S = 30  # the notebook's first cutoff of a half, once 30 s of history exist
SECOND_HALF_START_MIN = 45
MOVEMENT_LAG_S = 5  # the notebook's cutoffs were 5 s apart; the ball's movement is measured since the previous one
POSSESSING_SIDE = {1: "home", 2: "away"}
CARRIER_ROLE = "Unknown"
SG_WINDOW, SG_DEGREE = 13, 2  # the notebook's causal Savitzky-Golay filter: a quadratic through the last 13 positions
MAX_SPEED = 12.0  # m/s; faster movement is a tracking error
MIN_OUTFIELD_PLAYERS = 7  # per team, for the pitch control
GRID_X, GRID_Y = (axis.ravel() for axis in np.meshgrid(np.linspace(-50, 50, 21), np.linspace(-31.5, 31.5, 14)))
REACTION_S, MAX_RUN_SPEED, SPLIT_S = 0.30, 7.5, 0.50
ATTACKING_THIRD_X = 17.5
CONTESTED_MARGIN = 0.1  # a grid point is contested if the home control there is within 0.1 of an even 0.5


def trailing_slope_weights(window: int, degree: int, step_s: float) -> np.ndarray:
    """Weights that, dotted with the last `window` positions, give the slope at the last one of the least-squares
    polynomial through them, as scipy's savgol_coeffs(window, degree, deriv=1, delta=step_s, pos=window - 1).

    window: number of positions; degree: the polynomial's degree; step_s: seconds between positions.
    Returns (window,) weights, in 1/s.
    """
    times = (np.arange(window) - (window - 1)) * step_s  # the last position at time 0
    powers = np.vander(times, degree + 1, increasing=True)
    return np.linalg.pinv(powers)[1]  # the row giving the fitted linear coefficient, the slope at time 0


SLOPE_WEIGHTS = trailing_slope_weights(SG_WINDOW, SG_DEGREE, FRAME_S)


class EventModel:
    """The notebook's shot model with its decision threshold, and a fixed foul decision."""

    def __init__(self, submission_dir: str | PathLike):
        """Load the shot model's weights from submission_dir/WEIGHTS_FILE."""
        with np.load(Path(submission_dir) / WEIGHTS_FILE, allow_pickle=False) as weights:
            self.numeric_features = [str(name) for name in weights["numeric_features"]]
            self.categorical_features = [str(name) for name in weights["categorical_features"]]
            self.categories = json.loads(weights["categorical_levels_json"].item())
            self.medians = weights["numeric_impute"]
            self.means = weights["numeric_mean"]
            self.scales = weights["numeric_scale"]
            self.coefficients = weights["coefficients"]
            self.intercept = float(weights["intercept"])
            self.threshold = float(weights["threshold"])

    def predict(self, tracking: dict) -> np.ndarray:
        """(2,) the shot and foul decisions (1 an event, 0 none) for the 30 s after the cutoff, the last frame of
        `tracking`."""
        shot = self.shot_probability(shot_features(tracking)) >= self.threshold
        return np.array([int(shot), FOUL_DECISION], dtype=np.int64)

    def shot_probability(self, features: dict) -> float:
        """The probability of a shot from the features by name, as the notebook's pipeline gives it: numeric features
        standardised (a missing one takes its training median), categorical ones one-hot encoded (a value unseen in
        training gets zeros)."""
        numeric = np.array([features[name] for name in self.numeric_features], dtype=float)
        numeric = np.where(np.isfinite(numeric), numeric, self.medians)
        one_hot = [
            np.array(levels) == features[name] for name, levels in zip(self.categorical_features, self.categories)
        ]
        design = np.concatenate([(numeric - self.means) / self.scales, *one_hot])
        logit = np.clip(design @ self.coefficients + self.intercept, -40, 40)
        return float(1 / (1 + np.exp(-logit)))


def shot_features(tracking: dict) -> dict:
    """The model's features at the cutoff, the last frame of `tracking`, by name; NaN where they cannot be computed.

    tracking: the spec's input; reads home, away, ball, possession, active, time, frame and cutoff_time.
    Returns {feature: value}, numeric values as floats and categorical ones as strings.
    """
    ball_x, ball_y = tracking["ball"][-1]
    side = POSSESSING_SIDE.get(int(tracking["possession"][-1]), "Unknown")
    home_right = home_attacks_right(tracking["home"], tracking["away"])
    attacking_right = None if side == "Unknown" or home_right is None else home_right == (side == "home")
    progress = attack_progress(ball_x, attacking_right)
    return {
        "ball_goal_distance_m": float(np.hypot(2 * HALF_LENGTH_M - progress, ball_y)),
        "attack_progress_m": progress,
        "abs_ball_y_m": float(abs(ball_y)),
        "ball_z": np.nan,
        **ball_movement(tracking, attacking_right),
        "match_minute_proxy": match_minute(tracking),
        "carrier_distance_m": carrier_distance(tracking, side),
        "role_proxy_available": 0.0,  # 1 only when the carrier's role is known
        **pitch_shares(tracking, side, home_right),
        "possessing_side": side,
        "half": half_name(tracking["frame"][-1]),
        "possessor_role": CARRIER_ROLE,
    }


def half_name(frame: int) -> str:
    """The half of a DFL frame number, as the notebook names it."""
    return "secondHalf" if frame >= SECOND_HALF_FIRST_FRAME else "firstHalf"


def inside_pitch(positions: np.ndarray) -> np.ndarray:
    """(...) whether each (..., 2) position is known and on the pitch."""
    return (np.abs(positions[..., 0]) <= HALF_LENGTH_M) & (np.abs(positions[..., 1]) <= HALF_WIDTH_M)


def home_attacks_right(home: np.ndarray, away: np.ndarray) -> bool | None:
    """Whether the home team attacks toward +x: its players stood further left than the away players on average over
    the history (at kick-off each team is in its own half). None without positions of both teams."""
    home_x, away_x = home[..., 0], away[..., 0]
    if not np.isfinite(home_x).any() or not np.isfinite(away_x).any():
        return None
    return bool(np.nanmean(home_x) < np.nanmean(away_x))


def attack_progress(ball_x: float, attacking_right: bool | None) -> float:
    """Metres the ball has advanced from the goal line of the team in possession toward the goal it attacks."""
    if attacking_right is None:
        return np.nan
    return float(ball_x + HALF_LENGTH_M if attacking_right else HALF_LENGTH_M - ball_x)


def ball_movement(tracking: dict, attacking_right: bool | None) -> dict:
    """The ball's progress toward the goal attacked and its sideways distance over the last MOVEMENT_LAG_S seconds;
    NaN unless the same team had the ball in play at both ends."""
    lag = MOVEMENT_LAG_S * FRAMERATE
    names = ("progress_last_5s_m", "lateral_last_5s_m")
    if len(tracking["ball"]) <= lag or attacking_right is None:
        return dict.fromkeys(names, np.nan)
    then, now = -lag - 1, -1
    elapsed_s = tracking["time"][now] - tracking["time"][then]
    possession, active = tracking["possession"], tracking["active"]
    if abs(elapsed_s - MOVEMENT_LAG_S) > 1 or possession[then] != possession[now] or not (active[then] and active[now]):
        return dict.fromkeys(names, np.nan)
    (x_then, y_then), (x_now, y_now) = tracking["ball"][then], tracking["ball"][now]
    progress = attack_progress(x_now, attacking_right) - attack_progress(x_then, attacking_right)
    return dict(zip(names, (progress, float(abs(y_now - y_then)))))


def match_minute(tracking: dict) -> float:
    """The notebook's match-minute proxy: minutes since the half's first cutoff, plus 45 in the second half."""
    minutes = max(tracking["cutoff_time"] - FIRST_CUTOFF_S, 0) / 60
    return minutes + (SECOND_HALF_START_MIN if half_name(tracking["frame"][-1]) == "secondHalf" else 0)


def carrier_distance(tracking: dict, side: str) -> float:
    """Metres from the ball to the nearest player on the pitch of the team in possession; NaN if unknown."""
    if side == "Unknown":
        return np.nan
    players = tracking[side][-1]
    on_pitch = inside_pitch(players)
    if not on_pitch.any():
        return np.nan
    return float(np.linalg.norm(players[on_pitch] - tracking["ball"][-1], axis=1).min())


def pitch_shares(tracking: dict, side: str, home_right: bool | None) -> dict:
    """The notebook's kinematic pitch control at the cutoff, seen from the team in possession: its share of the
    pitch, its share of the third it attacks, and the share both teams contest. NaN unless the side in possession and
    the direction are known and both teams have MIN_OUTFIELD_PLAYERS outfield players with a velocity."""
    names = ("own_pitch_share_t", "own_attacking_third_share_t", "contested_share_t")
    if side == "Unknown" or home_right is None:
        return dict.fromkeys(names, np.nan)
    home = outfield_kinematics(tracking["home"], tracking["frame"], defends_left=home_right)
    away = outfield_kinematics(tracking["away"], tracking["frame"], defends_left=not home_right)
    if len(home) < MIN_OUTFIELD_PLAYERS or len(away) < MIN_OUTFIELD_PLAYERS:
        return dict.fromkeys(names, np.nan)
    home_first_s = arrival_times(home).min(axis=1)
    away_first_s = arrival_times(away).min(axis=1)
    home_control = 1 / (1 + np.exp(-(away_first_s - home_first_s) / SPLIT_S))
    own_control = home_control if side == "home" else 1 - home_control
    attacking_right = home_right == (side == "home")
    attacked_third = GRID_X >= ATTACKING_THIRD_X if attacking_right else GRID_X <= -ATTACKING_THIRD_X
    contested = np.abs(home_control - 0.5) < CONTESTED_MARGIN
    return dict(zip(names, (own_control.mean(), own_control[attacked_third].mean(), contested.mean())))


def outfield_kinematics(positions: np.ndarray, frames: np.ndarray, defends_left: bool) -> np.ndarray:
    """(players, 4) x, y, vx and vy at the cutoff of a team's players with a velocity (see cutoff_kinematics), without
    its goalkeeper (see goalkeeper)."""
    kinematics = cutoff_kinematics(positions, frames)
    keep = np.isfinite(kinematics).all(axis=1)
    keeper = goalkeeper(positions, defends_left)
    if keeper is not None:
        keep[keeper] = False
    return kinematics[keep]


def goalkeeper(positions: np.ndarray, defends_left: bool) -> int | None:
    """The column of a team's goalkeeper: of its players on the pitch at the cutoff, the one whose mean x over the
    history is nearest the goal it defends. None if no player is on the pitch."""
    on_pitch = np.flatnonzero(inside_pitch(positions[-1]))
    if not len(on_pitch):
        return None
    mean_x = np.nanmean(positions[:, on_pitch, 0], axis=0)  # finite: these players have a position at the cutoff
    return int(on_pitch[np.argmin(mean_x) if defends_left else np.argmax(mean_x)])


def cutoff_kinematics(positions: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """(players, 4) x, y, vx and vy of each player at the cutoff, as the notebook's causal Savitzky-Golay filter gives
    them; a row of NaN unless the last SG_WINDOW positions are consecutive frames on the pitch with no step faster than
    MAX_SPEED, and the velocity is not faster either.

    positions: (frames, players, 2) a team's positions; frames: (frames,) their DFL frame numbers.
    """
    result = np.full((positions.shape[1], 4), np.nan)
    if len(positions) < SG_WINDOW or np.any(np.diff(frames[-SG_WINDOW:]) != 1):
        return result
    window = positions[-SG_WINDOW:]
    valid = inside_pitch(window).all(axis=0)
    valid &= (np.linalg.norm(np.diff(window, axis=0), axis=-1) <= MAX_SPEED * FRAME_S).all(axis=0)
    if len(positions) > SG_WINDOW:
        # As in the notebook, a jump into the window's first position counts only from a position on the pitch.
        before = positions[-SG_WINDOW - 1]
        gap_frames = frames[-SG_WINDOW] - frames[-SG_WINDOW - 1]
        jump = np.linalg.norm(window[0] - before, axis=-1) > MAX_SPEED * FRAME_S * gap_frames
        valid &= ~(inside_pitch(before) & jump)
    velocity = np.tensordot(SLOPE_WEIGHTS, window, axes=1)  # (players, 2): the weights dotted along the frames
    valid &= np.linalg.norm(velocity, axis=1) <= MAX_SPEED
    result[valid] = np.column_stack([window[-1], velocity])[valid]
    return result


def arrival_times(players: np.ndarray) -> np.ndarray:
    """(grid points, players) seconds each player needs to reach each point of the grid: a reaction time, then a run at
    MAX_RUN_SPEED over the distance left after moving toward the point at the current velocity for the reaction time.

    players: (players, 4) x, y, vx and vy.
    """
    dx = GRID_X[:, None] - players[:, 0]
    dy = GRID_Y[:, None] - players[:, 1]
    distance = np.hypot(dx, dy)
    speed_toward = (dx * players[:, 2] + dy * players[:, 3]) / np.where(distance > 1e-6, distance, 1)
    return REACTION_S + np.maximum(distance - REACTION_S * speed_toward, 0) / MAX_RUN_SPEED
