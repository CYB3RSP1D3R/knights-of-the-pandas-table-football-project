"""Kinematics of tracked players: velocity, acceleration, and the athlete load ∫|a|² dt.

Two smoothings: kinematics() smooths the velocity twice (Savitzky-Golay slope of the positions, then Savitzky-Golay
smoothing of that velocity), as the pitch-control models do; gradient_kinematics() is the baseline's (one Savitzky-Golay
smoothing of the positions, then finite differences). Window lengths and polynomial orders are parameters of both.

All arrays are (frames, players, 2) or (frames, players), the players in the XY's column order
(xID). Frames where a player is off the pitch, or in a stretch too short for the filter, are NaN.
"""
import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter
from floodlight import XY
from floodlight.transforms.filter import savgol_lowpass

# Double Savitzky-Golay: 1 s windows at 25 Hz, local cubics
POSITION_WINDOW, VELOCITY_WINDOW, SAVGOL_ORDER = 25, 25, 3
# The baseline's single smoothing: 0.52 s windows at 25 Hz, local cubics
GRADIENT_WINDOW, GRADIENT_ORDER = 13, 3


def _velocity_xy(xy: XY, position_window: int, velocity_window: int, order: int) -> XY:
    """Velocity in m/s as an XY: the slope of a local polynomial over `position_window` frames,
    smoothed again by a local polynomial over `velocity_window` frames."""
    delta = 1 / xy.framerate
    vel = savgol_lowpass(xy, position_window, order, deriv=1, delta=delta, remove_short_seqs=True)
    return savgol_lowpass(vel, velocity_window, order, remove_short_seqs=True)


def velocities(
    xy: XY,
    position_window: int = POSITION_WINDOW,
    velocity_window: int = VELOCITY_WINDOW,
    order: int = SAVGOL_ORDER,
) -> NDArray[np.float64]:
    """(frames, players, 2) velocities in m/s, smoothed twice: the velocity of the smoothed trajectory (slope of a local
    cubic over `position_window` frames), then that velocity smoothed (local cubic over `velocity_window` frames)."""
    vel = _velocity_xy(xy, position_window, velocity_window, order)
    return vel.xy.reshape(len(xy), -1, 2)


def kinematics(
    xy: XY,
    position_window: int = POSITION_WINDOW,
    velocity_window: int = VELOCITY_WINDOW,
    order: int = SAVGOL_ORDER,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(frames, players, 2) velocities in m/s (as velocities() gives them) and accelerations in
    m/s²: the slope of a local polynomial over `velocity_window` frames of the velocity."""
    delta = 1 / xy.framerate
    vel = _velocity_xy(xy, position_window, velocity_window, order)
    acc = savgol_lowpass(vel, velocity_window, order, deriv=1, delta=delta, remove_short_seqs=True)
    return vel.xy.reshape(len(xy), -1, 2), acc.xy.reshape(len(xy), -1, 2)


def gradient_kinematics(
    xy: XY,
    window: int = GRADIENT_WINDOW,
    order: int = GRADIENT_ORDER,
    trim: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(frames, players, 2) velocities (m/s) and accelerations (m/s²) of the baseline: in every stretch
    of consecutive tracked frames, x and y are smoothed by a local polynomial over `window` frames and
    differentiated twice by central differences (np.gradient). With `trim`, the filter's edges are left
    out: half a window at both ends of every stretch, and stretches shorter than two windows."""
    dt, edge = 1 / xy.framerate, window // 2 if trim else 0
    pos = xy.xy.reshape(len(xy), -1, 2)
    vel, acc = np.full_like(pos, np.nan), np.full_like(pos, np.nan)
    for player in range(pos.shape[1]):
        tracked = np.isfinite(pos[:, player]).all(axis=1)
        change = np.diff(np.r_[False, tracked, False].astype(int))
        for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):  # [a, b)
            if b - a < window + 2 * edge:
                continue
            smooth = savgol_filter(pos[a:b, player], window, order, axis=0, mode="interp")
            v = np.gradient(smooth, dt, axis=0)
            keep = slice(edge, b - a - edge)
            vel[a + edge:b - edge, player] = v[keep]
            acc[a + edge:b - edge, player] = np.gradient(v, dt, axis=0)[keep]
    return vel, acc


def frame_load(acc: NDArray[np.float64], framerate: float) -> NDArray[np.float64]:
    """(frames, players) athlete load of every frame, |a|² dt in m²/s³; summed over the frames it is ∫|a|² dt."""
    return (acc**2).sum(axis=-1) / framerate


def frame_distance(vel: NDArray[np.float64], framerate: float) -> NDArray[np.float64]:
    """(frames, players) distance covered in every frame, |v| dt in m."""
    return np.hypot(vel[..., 0], vel[..., 1]) / framerate
