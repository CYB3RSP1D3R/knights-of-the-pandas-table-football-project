"""The baseline's cleaning: impossible steps are blanked and nothing else is changed (restore_trajectories
in trajectory_restoring.py is the full cleaning). Positions outside the lines are kept."""

import numpy as np
from floodlight import XY

MAX_SPEED_MS = 12.0  # m/s; a faster step between two frames is a tracking error


def remove_speed_jumps(xy: XY, max_speed_ms: float = MAX_SPEED_MS) -> tuple[XY, int]:
    """Copy of `xy` without both frames of every step between two tracked frames that is faster
    than `max_speed_ms`, and the number of such steps."""
    pos = xy.xy.reshape(len(xy), -1, 2).copy()
    tracked = np.isfinite(pos).all(axis=2)
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=2) * xy.framerate
    jump = tracked[:-1] & tracked[1:] & (speed > max_speed_ms)  # (frames - 1, players): f -> f + 1
    blank = np.zeros_like(tracked)
    blank[:-1] |= jump
    blank[1:] |= jump
    pos[blank] = np.nan
    cleaned = XY(pos.reshape(len(xy), -1), framerate=xy.framerate, direction=xy.direction)
    return cleaned, int(jump.sum())
