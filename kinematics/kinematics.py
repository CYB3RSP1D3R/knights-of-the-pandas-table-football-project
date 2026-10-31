"""Kinematics of tracked players: double-smoothed velocity, acceleration, and the athlete load ∫|a|² dt.

All arrays are (frames, players, 2) or (frames, players), with the players in the XY's column order (xID). Frames
where a player is off the pitch, or in a stretch shorter than the filter window, are NaN.
"""
import numpy as np
from numpy.typing import NDArray
from floodlight import XY
from floodlight.transforms.filter import savgol_lowpass

POSITION_WINDOW, VELOCITY_WINDOW, SAVGOL_ORDER = 25, 25, 3 # double Savitzky-Golay: 1 s windows at 25 Hz, local cubics


def _velocity_xy(xy: XY, position_window: int, velocity_window: int, order: int) -> XY:
    """Velocity in m/s as an XY: the slope of a local polynomial over `position_window` frames, smoothed again by a
    local polynomial over `velocity_window` frames."""
    vel = savgol_lowpass(xy, position_window, order, deriv=1, delta=1 / xy.framerate, remove_short_seqs=True)
    return savgol_lowpass(vel, velocity_window, order, remove_short_seqs=True)


def velocities(
    xy: XY,
    position_window: int = POSITION_WINDOW,
    velocity_window: int = VELOCITY_WINDOW,
    order: int = SAVGOL_ORDER
) -> NDArray[np.float64]:
    """(frames, players, 2) velocities in m/s, smoothed twice: the velocity of the smoothed trajectory (slope of a
    local cubic over `position_window` frames), then that velocity smoothed (local cubic over `velocity_window`)."""
    return _velocity_xy(xy, position_window, velocity_window, order).xy.reshape(len(xy), -1, 2)


def kinematics(
    xy: XY,
    position_window: int = POSITION_WINDOW,
    velocity_window: int = VELOCITY_WINDOW,
    order: int = SAVGOL_ORDER
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(frames, players, 2) velocities (m/s, as in velocities()) and accelerations (m/s²): the slope of a local
    polynomial over `velocity_window` frames of the double-smoothed velocity."""
    vel = _velocity_xy(xy, position_window, velocity_window, order)
    acc = savgol_lowpass(vel, velocity_window, order, deriv=1, delta=1 / xy.framerate, remove_short_seqs=True)
    return vel.xy.reshape(len(xy), -1, 2), acc.xy.reshape(len(xy), -1, 2)


def frame_load(acc: NDArray[np.float64], framerate: float) -> NDArray[np.float64]:
    """(frames, players) athlete load of every frame, |a|² dt in m²/s³: summed over frames it is ∫|a|² dt."""
    return (acc ** 2).sum(axis=-1) / framerate


def frame_distance(vel: NDArray[np.float64], framerate: float) -> NDArray[np.float64]:
    """(frames, players) distance covered in every frame, |v| dt in m."""
    return np.hypot(vel[..., 0], vel[..., 1]) / framerate
