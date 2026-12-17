"""Checks that the possession forecast (possession_forecast/forecast_model.py) reads the course kit's input."""

import numpy as np
import pytest

from possession_forecast.forecast_model import N_FUTURE, VEL_LAG, ForecastModel, feature_values, parse_tracking

WEIGHTS_FOLDER = "possession_forecast"


def kit_half(frames: int, players: int = 11) -> dict:
    """A half so far in the kit's format: players spread over the pitch and walking along +x, the last player of each
    team off the pitch (NaN), the ball near the first home player, home in possession with possession unavailable (0)
    at the last frame."""
    rng = np.random.default_rng(0)
    seconds = np.arange(frames) / 25
    start = rng.uniform([-50, -30], [50, 30], size=(players, 2))
    home = np.repeat(start[None], frames, axis=0)
    home[..., 0] += seconds[:, None]
    away = home * [-1, 1]
    home[:, -1] = np.nan
    away[:, -1] = np.nan
    possession = np.ones(frames, dtype=np.int8)
    possession[-1] = 0
    return {
        "home": home,
        "away": away,
        "ball": home[:, 0] + [0.5, 0.0],
        "possession": possession,
        "active": np.ones(frames, dtype=bool),
        "time": seconds,
        "framerate": 25,
    }


def test_kit_dict_is_mapped_onto_the_model_arrays():
    tracking = kit_half(100)
    arrays = parse_tracking(tracking)
    assert np.isnan(arrays["lab"][-1]) and (arrays["lab"][:-1] == 1).all()
    np.testing.assert_array_equal(arrays["bx"], tracking["ball"][:, 0])
    np.testing.assert_array_equal(arrays["home_now"], tracking["home"][-1])
    np.testing.assert_array_equal(arrays["away_prev"], tracking["away"][-1 - VEL_LAG])


@pytest.mark.parametrize("frames", [3, 100, 4000])
def test_predict_reads_the_kit_dict(frames):
    model = ForecastModel(WEIGHTS_FOLDER, strict=True)
    assert model.weights is not None
    labels = model.predict(kit_half(frames))
    assert labels.shape == (N_FUTURE,) and labels.dtype.kind == "i" and np.isin(labels, [1, 2]).all()
    assert model.last_error is None


def test_kit_dict_gives_the_same_forecast_as_the_arrays():
    tracking = kit_half(1000)
    model = ForecastModel(WEIGHTS_FOLDER, strict=True)
    expected = model.predict_from_arrays(
        lab=np.r_[tracking["possession"][:-1], 1],
        ip=tracking["active"].astype(int),
        bx=tracking["ball"][:, 0],
        by=tracking["ball"][:, 1],
        home_now=tracking["home"][-1],
        home_prev=tracking["home"][-1 - VEL_LAG],
        away_now=tracking["away"][-1],
        away_prev=tracking["away"][-1 - VEL_LAG],
    )
    np.testing.assert_array_equal(model.predict(tracking), expected)


def test_kit_events_reach_the_features_and_change_nothing_else():
    tracking = kit_half(1000)
    tracking |= {
        "home_ids": np.array([f"H{i}" for i in range(11)]),
        "away_ids": np.array([f"A{i}" for i in range(11)]),
        "event_time": np.array([30.0, 38.0]),
        "event_available_time": np.array([30.0, 38.0]),
        "event_type": np.array(["Play", "TacklingGame"]),
        "event_attributes": np.array(['{"Player": "H1", "Team": "C1"}', '{"Winner": "A2", "WinnerTeam": "C2"}']),
        "cutoff_time": 39.96,
    }
    with_events = parse_tracking(tracking)
    without_events = parse_tracking(kit_half(1000))
    label = np.ones(1000, dtype=int)
    values = feature_values(label, **{name: value for name, value in with_events.items() if name != "lab"})
    assert values["e_events_10s"] == 2 and values["e_last_tackle"] == 1 and values["e_last_own"] == 0
    away = feature_values(2 * label, **{name: value for name, value in with_events.items() if name != "lab"})
    assert values["own_is_home"] == 1 and away["own_is_home"] == 0
    assert np.isnan(feature_values(label, **{n: v for n, v in without_events.items() if n != "lab"})["e_events_10s"])
    model = ForecastModel(WEIGHTS_FOLDER, strict=True)
    assert model.predict(tracking).shape == (N_FUTURE,) and model.last_error is None
