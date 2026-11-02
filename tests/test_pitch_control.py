"""Checks of the pitch-control models on synthetic tracks (two teams of 11 with a tracking gap and a late substitute).

The original model notebook's two checks of the arrival-time model (zero velocity gives Voronoi; a running player
gains cells ahead and loses cells behind), the areas of every model sum to the pitch, and swapping home and away
gives 1 - control.
"""

import numpy as np
import pytest
from floodlight import XY, Pitch

from kinematics.kinematics import velocities
from pitch_control import pitch_control_models as pc

T, PLAYERS, GRID = 300, 11, 30
FRAMES = range(10, T, 40)
SUBSTITUTE_ON = 120  # first frame of the substitutes (the last player of each team)


def _team(rng: np.random.Generator) -> XY:
    xy = np.cumsum(rng.normal(0, 0.15, (T, PLAYERS * 2)), axis=0) + rng.uniform(-30, 30, PLAYERS * 2)
    xy[50:80, 2:4] = np.nan  # a gap
    xy[:SUBSTITUTE_ON, -2:] = np.nan  # a substitute coming on
    return XY(xy, framerate=25)


@pytest.fixture(scope="module")
def match() -> dict:
    rng = np.random.default_rng(0)
    home, away = _team(rng), _team(rng)
    ball = XY(np.cumsum(rng.normal(0, 0.4, (T, 2)), axis=0), framerate=25)
    return dict(
        home=home,
        away=away,
        ball=ball,
        home_v=velocities(home),
        away_v=velocities(away),
        pitch=Pitch.from_template("dfl", length=105, width=68, sport="football"),
        movement=pc.fit_movement_model([home, away]),
    )


def _areas(m: dict, model: str, home: str = "home", away: str = "away") -> np.ndarray:
    h, a, hv, av, pitch = m[home], m[away], m[f"{home}_v"], m[f"{away}_v"], m["pitch"]
    if model == "voronoi":
        return pc.voronoi_areas(h, a, pitch, FRAMES, GRID)
    if model == "higgins":
        return pc.higgins_areas(h, a, pitch, FRAMES, GRID, hv, av)
    if model == "fb":
        return pc.fernandez_bornn_areas(h, a, m["ball"], pitch, FRAMES, GRID, hv, av)
    if model == "kde":
        return pc.kde_areas(h, a, pitch, FRAMES, m["movement"], GRID, hv, av)
    return pc.fujimura_sugihara_areas(h, a, pitch, FRAMES, GRID, hv, av)


def _control(m: dict, model: str, home: str = "home", away: str = "away") -> np.ndarray:
    h, a, hv, av, pitch = m[home], m[away], m[f"{home}_v"], m[f"{away}_v"], m["pitch"]
    if model == "voronoi":
        return pc.voronoi_control(h, a, pitch, FRAMES, GRID)
    if model == "higgins":
        return pc.higgins_control(h, a, pitch, FRAMES, GRID, hv, av)
    if model == "fb":
        return pc.fernandez_bornn_control(h, a, m["ball"], pitch, FRAMES, GRID, hv, av)
    if model == "kde":
        return pc.kde_control(h, a, pitch, FRAMES, m["movement"], GRID, hv, av)
    return pc.fujimura_sugihara_control(h, a, pitch, FRAMES, GRID, hv, av)


MODELS = ["voronoi", "higgins", "fb", "kde", "fs"]


def test_zero_velocity_arrival_times_give_voronoi(match):
    still = np.zeros((T, PLAYERS, 2))
    arrival = pc.higgins_areas(match["home"], match["away"], match["pitch"], FRAMES, GRID, still, still)
    voronoi = pc.voronoi_areas(match["home"], match["away"], match["pitch"], FRAMES, GRID)
    assert np.array_equal(arrival, voronoi, equal_nan=True)


def test_running_player_gains_cells_ahead_and_loses_cells_behind(match):
    f = FRAMES[0]
    pos, _, _ = pc._both(match["home"], match["away"], f)
    vel = np.zeros_like(pos)
    vel[0] = [6.0, 2.0]  # one player runs at 6.3 m/s, everyone else stands
    cells = pc._cells(match["pitch"], 100, centres=True)
    still = pc._higgins_arrival(cells, pos, np.zeros_like(pos), 7.5, 0.3).argmin(axis=1)
    running = pc._higgins_arrival(cells, pos, vel, 7.5, 0.3).argmin(axis=1)
    ahead = (cells - pos[0]) @ vel[0]
    gained, lost = (running == 0) & (still != 0), (still == 0) & (running != 0)
    assert gained.any() and (ahead[gained] > 0).all() and (ahead[lost] < 0).all()


@pytest.mark.parametrize("model", MODELS)
def test_areas_sum_to_the_pitch(match, model):
    areas = _areas(match, model)
    assert np.allclose(np.nansum(areas, axis=1), 105 * 68)
    substitutes, off = areas[:, [PLAYERS - 1, 2 * PLAYERS - 1]], np.array(FRAMES) < SUBSTITUTE_ON
    assert off.any() and np.isnan(substitutes[off]).all() and not np.isnan(substitutes[~off]).any()


@pytest.mark.parametrize("model", MODELS)
def test_swapping_home_and_away_mirrors_the_control(match, model):
    assert np.allclose(_control(match, model, "away", "home"), 1 - _control(match, model), atol=1e-6)
