"""Pitch control models.

Each *_control function evaluates, for every frame of a clip, the probability that the home team controls each point
of a grid over the pitch, and returns these masks as one (frames, grid, grid) array in [0, 1]: 1 = home, 0 = away,
0.5 = even. Row 0 lies on pitch.ylim[0] and column 0 on pitch.xlim[0]. The models that use velocities compute them
when home_v and away_v are not given; pass velocities(home) and velocities(away) to reuse them across models.

Each *_areas function splits the pitch between the players instead: it returns the area (m²) that every player owns
in every frame, as one (frames, home.N + away.N) array (home players first, in xID order; NaN for players off the
pitch). Its grid points are the centres of grid × grid equal cells, so the areas of a frame sum to the pitch area.
"""
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
from scipy.spatial.distance import cdist
from scipy.special import expit
from floodlight import XY, Pitch

from kinematics.kinematics import velocities

GRID = 300 # grid points per side; the smooth models look the same at 150 and run 4 times faster
TIE_M = 1e-6 # distances closer than this (m) count as equal; they differ only by rounding

FB_LOOKAHEAD_S = 0.5 # Fernández & Bornn centre a player's influence where he will be 0.5 s later
FB_MAX_SPEED = 13.0 # m/s; the speed at which the influence would collapse into a line
FB_MAX_RATIO = 0.95 # caps the stretch, so a speed glitch above FB_MAX_SPEED cannot make the ellipse singular
FB_RADIUS_M = (4.0, 10.0) # influence radius next to the ball and far from it
FB_RADIUS_FAR_M = 18.0 # distance to the ball from which the radius is at its maximum

TABLE_M = 0.5 # resolution (m) of the lookup tables in the player's frame
TABLE_SPEED_STEP = 0.25 # m/s; speed resolution of the Fujimura & Sugihara table
TABLE_REACH_M = 130.0 # the Fujimura & Sugihara table covers the pitch diagonal (125 m)
ARRIVAL_TOL_M = 0.001 # arrival times are searched until the point is this close (m) to being reached


def _cells(pitch: Pitch, grid: int, centres: bool = False) -> NDArray[np.float64]:
    """(grid * grid, 2) grid points over the pitch, row by row from pitch.ylim[0]: from line to line, or with
    `centres` the centres of grid × grid equal cells (each standing for the same area)."""
    def axis(lim: tuple[float, float]) -> NDArray[np.float64]:
        half_cell = (lim[1] - lim[0]) / (2 * grid) if centres else 0.0
        return np.linspace(lim[0] + half_cell, lim[1] - half_cell, grid)
    x, y = np.meshgrid(axis(pitch.xlim), axis(pitch.ylim))
    return np.column_stack([x.ravel(), y.ravel()])


def _areas(owner: NDArray[np.int64], on_pitch: NDArray[np.bool_], pitch: Pitch) -> NDArray[np.float64]:
    """(players,) area in m² of the cells each player owns; `owner` indexes the players on the pitch."""
    cell_area = np.ptp(pitch.xlim) * np.ptp(pitch.ylim) / owner.size
    areas = np.full(len(on_pitch), np.nan)
    areas[on_pitch] = np.bincount(owner, minlength=on_pitch.sum()) * cell_area
    return areas


def _both(home: XY, away: XY, f: int, home_v: NDArray[np.float64] | None = None,
          away_v: NDArray[np.float64] | None = None) -> tuple[NDArray, NDArray, NDArray[np.bool_]]:
    """Positions and velocities of the players of both teams on the pitch at frame f (home first), and which of
    all home.N + away.N players they are."""
    pos = np.vstack([home.xy[f].reshape(-1, 2), away.xy[f].reshape(-1, 2)])
    on_pitch = ~np.isnan(pos).any(axis=1)
    vel = [np.zeros((xy.N, 2)) if v is None else np.nan_to_num(v[f]) for xy, v in ((home, home_v), (away, away_v))]
    return pos[on_pitch], np.vstack(vel)[on_pitch], on_pitch


def _team(
    xy: XY,
    f: int,
    vel: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Positions (n, 2) and velocities (n, 2) of the team's n players on the pitch at frame f. Unknown velocities
    (stretches too short to filter) and all velocities when `vel` is None are zero."""
    pos = xy.xy[f].reshape(-1, 2)
    on_pitch = ~np.isnan(pos).any(axis=1)
    v = np.zeros_like(pos) if vel is None else np.nan_to_num(vel[f])
    return pos[on_pitch], v[on_pitch]


def _player_frame(
    rel: NDArray[np.float64],
    vel: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Offsets `rel` (..., players, 2) from each player in his own frame: distance ahead along his direction of motion
    and distance to the side (left and right alike), both (..., players), plus his speed (players,)."""
    speed = np.hypot(vel[:, 0], vel[:, 1])
    direction = vel / np.maximum(speed, np.finfo(float).tiny)[:, None]
    u = np.where(speed[:, None] > 0, direction, [1.0, 0.0]) # +x for a standing player
    ahead = rel[..., 0] * u[:, 0] + rel[..., 1] * u[:, 1]
    side = np.abs(rel[..., 1] * u[:, 0] - rel[..., 0] * u[:, 1])
    return ahead, side, speed


def voronoi_control(
    home: XY,
    away: XY,
    pitch: Pitch,
    frames: Sequence[int],
    grid: int = GRID,
    p: float = 2.0
) -> NDArray[np.float32]:
    """Voronoi under the Minkowski distance of order p (1 = Manhattan, 2 = Euclidean, np.inf = Chebyshev): 1 where a
    home player is nearest, 0 where an away player is, 0.5 where both are equally near.

    Kim (2004), Voronoi analysis of a soccer game, Nonlinear Analysis: Modelling and Control 9(3), 233-240.
    https://doi.org/10.15388/NA.2004.9.3.15154"""
    cells = _cells(pitch, grid)
    control = np.empty((len(frames), grid, grid), np.float32)
    for i, f in enumerate(frames):
        home_d, away_d = (cdist(_team(xy, f)[0], cells, metric="minkowski", p=p).min(axis=0) for xy in (home, away))
        owner = np.where(np.isclose(home_d, away_d, rtol=0, atol=TIE_M), 0.5, home_d < away_d).reshape(grid, grid)
        control[i] = median_filter(owner, size=3) # 3 x 3 majority: removes single-cell specks where three players tie
    return control


def voronoi_areas(
    home: XY,
    away: XY,
    pitch: Pitch,
    frames: Sequence[int],
    grid: int = GRID,
    p: float = 2.0
) -> NDArray[np.float64]:
    """Area of each player's Voronoi cell under the Minkowski distance of order p, as in voronoi_control: the cells
    to which he is the nearest player (a cell at equal distance goes to the first of them)."""
    cells = _cells(pitch, grid, centres=True)
    areas = np.full((len(frames), home.N + away.N), np.nan)
    for i, f in enumerate(frames):
        pos, _, on_pitch = _both(home, away, f)
        if len(pos):
            areas[i] = _areas(cdist(pos, cells, metric="minkowski", p=p).argmin(axis=0), on_pitch, pitch)
    return areas


def fernandez_bornn_control(
    home: XY,
    away: XY,
    ball: XY,
    pitch: Pitch,
    frames: Sequence[int], grid: int = GRID,
    home_v: NDArray[np.float64] | None = None,
    away_v: NDArray[np.float64] | None = None
) -> NDArray[np.float32]:
    """Fernández & Bornn (2018): each player's influence is a bivariate normal centred FB_LOOKAHEAD_S ahead along his
    velocity, stretched along his direction of motion the faster he runs and wider the farther he is from the ball,
    scaled to 1 at his own position. Home control = logistic(summed home influence - summed away influence).

    Fernández & Bornn (2018), Wide open spaces: a statistical technique for measuring space creation in professional
    soccer, MIT Sloan Sports Analytics Conference. No DOI:
    https://sloansportsconference.com/research-papers/wide-open-spaces-a-statistical-technique-for-measuring-space-creation-in-professional-soccer"""
    home_v = velocities(home) if home_v is None else home_v
    away_v = velocities(away) if away_v is None else away_v
    cells = _cells(pitch, grid)

    def influence(players: NDArray[np.float64], vel: NDArray[np.float64],
                  ball_xy: NDArray[np.float64]) -> NDArray[np.float64]:
        to_ball = np.hypot(*(players - ball_xy).T)
        radius = np.minimum(FB_RADIUS_M[0] + (FB_RADIUS_M[1] - FB_RADIUS_M[0]) * (to_ball / FB_RADIUS_FAR_M) ** 3,
                            FB_RADIUS_M[1]) # a cubic in the distance to the ball, following the curve in the paper
        ratio = np.minimum((np.hypot(*vel.T) / FB_MAX_SPEED) ** 2, FB_MAX_RATIO)
        sd = np.stack([radius * (1 + ratio) / 2, radius * (1 - ratio) / 2], axis=-1) # (players, 2): along, across
        c, s = (f(np.arctan2(vel[:, 1], vel[:, 0])) for f in (np.cos, np.sin))
        rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2) # (players, 2, 2)
        precision = rot @ (np.eye(2) / sd[:, None, :] ** 2) @ rot.transpose(0, 2, 1) # inverse covariance R S S Rᵀ
        mean = players + FB_LOOKAHEAD_S * vel
        d_cell, d_self = cells[:, None] - mean, players - mean # (cells, players, 2), (players, 2)
        q_cell = np.einsum("cpi,pij,cpj->cp", d_cell, precision, d_cell) # squared Mahalanobis distances
        q_self = np.einsum("pi,pij,pj->p", d_self, precision, d_self)
        return np.exp((q_self - q_cell) / 2).sum(axis=1) # (cells,)

    control = np.empty((len(frames), grid, grid), np.float32)
    for i, f in enumerate(frames):
        ball_xy = ball.xy[f, :2]
        diff = influence(*_team(home, f, home_v), ball_xy) - influence(*_team(away, f, away_v), ball_xy)
        control[i] = expit(diff).reshape(grid, grid)
    return control


def fit_movement_model(xys: list[XY], horizons_s: tuple[float, ...] = (1, 2, 3, 4, 5),
                       speed_edges: tuple[float, ...] = (0, 1, 2.5, 4, 6, np.inf), bandwidth_m: float = 0.75,
                       step: int = 5) -> dict:
    """Kernel-density movement model from all players in `xys`, e.g. both teams of both halves. For every horizon and
    speed class: where a player is that many seconds later, in his own frame (ahead = his direction of motion), as a
    2D histogram of the observed displacements smoothed by a Gaussian kernel of width `bandwidth_m`. Uses every
    `step`-th frame. Returns the model for kde_control.

    Brefeld, Lasek & Mair (2019), Probabilistic movement models and zones of control, Machine Learning.
    https://doi.org/10.1007/s10994-018-5725-1"""
    data = [(xy.xy.reshape(len(xy), -1, 2), velocities(xy), xy.framerate) for xy in xys]
    tables = []
    for horizon in horizons_s:
        samples = [] # (speed, ahead, side) of every displacement after `horizon` seconds
        for pos, vel, rate in data:
            lag = round(horizon * rate)
            t = np.arange(0, len(pos) - lag, step)
            start, end, v = (a.reshape(-1, 2) for a in (pos[t], pos[t + lag], vel[t]))
            ok = ~np.isnan(np.hstack([start, end, v])).any(axis=1)
            ahead, side, speed = _player_frame(end[ok] - start[ok], v[ok])
            samples.append(np.column_stack([speed, ahead, side]))
        samples = np.vstack(samples)
        reach = np.ceil(np.abs(samples[:, 1:]).max() + 3 * bandwidth_m) # the table covers every observation
        ahead_edges = np.arange(-reach, reach + TABLE_M / 2, TABLE_M)
        side_edges = np.arange(0, reach + TABLE_M / 2, TABLE_M)
        speed_class = np.digitize(samples[:, 0], speed_edges[1:-1])
        table = np.zeros((len(speed_edges) - 1, len(ahead_edges) - 1, len(side_edges) - 1))
        for k in range(len(table)):
            counts = np.histogram2d(*samples[speed_class == k, 1:].T, bins=[ahead_edges, side_edges])[0]
            smooth = gaussian_filter(counts, bandwidth_m / TABLE_M, mode=("constant", "reflect")) # reflect = the fold
            table[k] = smooth / max(2 * smooth.sum() * TABLE_M ** 2, 1) # per m²; left and right share the folded mass
        tables.append(dict(horizon=horizon, reach=reach, table=table))
    return dict(speed_edges=np.asarray(speed_edges, float), tables=tables)


def kde_control(home: XY, away: XY, pitch: Pitch, frames: Sequence[int], model: dict, grid: int = GRID,
                home_v: NDArray[np.float64] | None = None, away_v: NDArray[np.float64] | None = None,
                min_density: float = 1e-4) -> NDArray[np.float32]:
    """Control under a movement model from fit_movement_model. At the shortest horizon at which a player is likely to
    be at a cell (density above `min_density` per m²), it compares the most likely home and away players there:
    control = p_home / (p_home + p_away), so the most likely player's team gets more than 0.5, as in Brefeld et al.
    Cells that no one reaches within the longest horizon get 0.5.

    Brefeld, Lasek & Mair (2019), Probabilistic movement models and zones of control, Machine Learning.
    https://doi.org/10.1007/s10994-018-5725-1"""
    home_v = velocities(home) if home_v is None else home_v
    away_v = velocities(away) if away_v is None else away_v
    cells = _cells(pitch, grid)
    edges = model["speed_edges"][1:-1]

    def most_likely(players: NDArray[np.float64], vel: NDArray[np.float64], points: NDArray[np.float64],
                    entry: dict) -> NDArray[np.float64]:
        """(points,) density of the team's most likely player at each point after entry["horizon"] seconds."""
        ahead, side, speed = _player_frame(points[:, None] - players, vel)
        coords = (np.broadcast_to(np.digitize(speed, edges), ahead.shape), # speed class
                  (ahead + entry["reach"]) / TABLE_M - 0.5, side / TABLE_M - 0.5) # bin centres are integers
        density = map_coordinates(entry["table"], [c.ravel() for c in coords], order=1, mode="nearest")
        return density.reshape(ahead.shape).max(axis=1)

    control = np.empty((len(frames), grid, grid), np.float32)
    for i, f in enumerate(frames):
        (home_xy, home_vel), (away_xy, away_vel) = _team(home, f, home_v), _team(away, f, away_v)
        result = np.full(len(cells), 0.5)
        todo = np.arange(len(cells)) # cells not yet reached
        for entry in model["tables"]: # shortest horizon first
            p_home = most_likely(home_xy, home_vel, cells[todo], entry)
            p_away = most_likely(away_xy, away_vel, cells[todo], entry)
            reached = np.maximum(p_home, p_away) > min_density
            result[todo[reached]] = p_home[reached] / (p_home[reached] + p_away[reached])
            todo = todo[~reached]
        control[i] = result.reshape(grid, grid)
    return control


def _fs_arrival_time(ahead: NDArray[np.float64], side: NDArray[np.float64], speed: float, vmax: float, alpha: float,
                     radius: float, t_max: float) -> NDArray[np.float64]:
    """Earliest time at which a Fujimura & Sugihara player running at `speed` along +x gets within `radius` of
    (ahead, side) (arrays that broadcast). At time t he can be anywhere in the disc centred A·speed ahead with radius
    vmax·(t - A), A = (1 - exp(-αt)) / α (A = 0 for an infinite α: he runs at vmax at once). The distance from a
    point to that disc shrinks by at most vmax per second, so stepping t by (distance - radius) / vmax never passes
    the first arrival, even where a fast player passes a point and leaves it behind."""
    shape = np.broadcast(ahead, side).shape
    ahead, side = (np.broadcast_to(a, shape).ravel() for a in (ahead, side))
    t, todo = np.zeros(ahead.size), np.arange(ahead.size)
    while todo.size:
        a = np.zeros(todo.size) if np.isinf(alpha) else -np.expm1(-alpha * t[todo]) / alpha
        gap = np.hypot(ahead[todo] - a * speed, side[todo]) - vmax * (t[todo] - a) - radius # still to go (m)
        t[todo] += np.maximum(gap, 0) / vmax
        todo = todo[(gap > ARRIVAL_TOL_M) & (t[todo] < t_max)]
    return np.minimum(t, t_max).reshape(shape)


@lru_cache(maxsize=8)
def _fs_table(vmax: float, a_max: float, reaction_s: float, control_radius_m: float,
              t_max: float) -> NDArray[np.float64]:
    """(speeds, ahead, side) arrival times in s in the player's frame for every speed, computed once per parameter
    set (about 0.5 s). During reaction_s the player keeps his velocity."""
    alpha = a_max / vmax # 1/s; k/m in the equation of fujimura_sugihara_control
    speeds = np.arange(0, vmax + TABLE_SPEED_STEP / 2, TABLE_SPEED_STEP)
    ahead = np.arange(-TABLE_REACH_M, TABLE_REACH_M + TABLE_M / 2, TABLE_M)
    side = np.arange(0, TABLE_REACH_M + TABLE_M / 2, TABLE_M)
    return np.stack([reaction_s + _fs_arrival_time(ahead[:, None] - reaction_s * s, side, s, vmax, alpha,
                                                   control_radius_m, t_max)
                     for s in speeds])


def _fs_arrival(table: NDArray[np.float64], cells: NDArray[np.float64], players: NDArray[np.float64],
                vel: NDArray[np.float64], vmax: float) -> NDArray[np.float64]:
    """(cells, players) time at which each player reaches each cell."""
    a, d, speed = _player_frame(cells[:, None] - players, vel)
    coords = (np.broadcast_to(np.minimum(speed, vmax) / TABLE_SPEED_STEP, a.shape), (a + TABLE_REACH_M) / TABLE_M,
              d / TABLE_M)
    return map_coordinates(table, [c.ravel() for c in coords], order=1, mode="nearest").reshape(a.shape)


def fujimura_sugihara_control(home: XY, away: XY, pitch: Pitch, frames: Sequence[int], grid: int = GRID,
                              home_v: NDArray[np.float64] | None = None, away_v: NDArray[np.float64] | None = None,
                              vmax: float = 9.0, a_max: float = 5.5, sigma_s: float = 0.45, reaction_s: float = 0.0,
                              control_radius_m: float = 0.5, t_max: float = 10.0) -> NDArray[np.float32]:
    """Time-to-arrival control. Fujimura & Sugihara's motion model (m·x'' = F·n - k·x': a player keeps part of his
    current velocity, accelerates at a_max from standstill and tops out at vmax) gives every player's arrival time at
    every cell; Spearman's logistic uncertainty of the arrival time (standard deviation sigma_s) turns the home and
    away team's earliest arrivals into the probability that home is there first. During reaction_s a player keeps
    his velocity. A cell counts as reached within control_radius_m (a leg's reach): as a point mass, a player
    sprinting at 9 m/s needs over 2 s to touch a spot 10 cm beside his line 1 m ahead. With a_max = np.inf a player
    runs at vmax at once after reaction_s: Spearman's constant-speed model.

    Fujimura & Sugihara (2005), Geometric analysis and quantitative evaluation of sport teamwork, Systems and
    Computers in Japan. https://doi.org/10.1002/scj.20254
    Spearman (2018), Beyond expected goals, MIT Sloan Sports Analytics Conference. No DOI:
    https://www.researchgate.net/publication/327139841_Beyond_Expected_Goals"""
    home_v = velocities(home) if home_v is None else home_v
    away_v = velocities(away) if away_v is None else away_v
    cells = _cells(pitch, grid)
    table = _fs_table(vmax, a_max, reaction_s, control_radius_m, t_max)

    control = np.empty((len(frames), grid, grid), np.float32)
    for i, f in enumerate(frames):
        t_home, t_away = (_fs_arrival(table, cells, *_team(xy, f, v), vmax).min(axis=1)
                          for xy, v in ((home, home_v), (away, away_v)))
        control[i] = expit((t_away - t_home) * np.pi / (np.sqrt(3) * sigma_s)).reshape(grid, grid)
    return control


def fujimura_sugihara_areas(home: XY, away: XY, pitch: Pitch, frames: Sequence[int], grid: int = GRID,
                            home_v: NDArray[np.float64] | None = None, away_v: NDArray[np.float64] | None = None,
                            vmax: float = 9.0, a_max: float = 5.5, reaction_s: float = 0.0,
                            control_radius_m: float = 0.5, t_max: float = 10.0) -> NDArray[np.float64]:
    """Area each player reaches first under the motion model of fujimura_sugihara_control (same parameters; a cell
    that two players reach at the same time goes to the first of them)."""
    home_v = velocities(home) if home_v is None else home_v
    away_v = velocities(away) if away_v is None else away_v
    cells = _cells(pitch, grid, centres=True)
    table = _fs_table(vmax, a_max, reaction_s, control_radius_m, t_max)
    areas = np.full((len(frames), home.N + away.N), np.nan)
    for i, f in enumerate(frames):
        pos, vel, on_pitch = _both(home, away, f, home_v, away_v)
        if len(pos):
            areas[i] = _areas(_fs_arrival(table, cells, pos, vel, vmax).argmin(axis=1), on_pitch, pitch)
    return areas
