"""Checks of the possession forecast's training and scoring (pipelines/possession.py) on synthetic input."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from pipelines import possession
from pipelines.possession import graders_cutoffs, macro_f1, switch_count_mae
from possession_forecast import forecast_model as fm
from possession_forecast.forecast_model import EVENT_FEATURES, event_features, event_table


def test_graders_cutoffs_need_1000_frames_in_play_before_and_after():
    active = np.zeros(6000, dtype=bool)
    active[100:2150] = True  # frames 100-2149 in play: cutoffs from 1099 (1,000 frames in play) to 1149 (2149 last)
    active[3000:4500] = True  # too short for any cutoff
    np.testing.assert_array_equal(graders_cutoffs(active), [1099, 1124, 1149])


def test_event_features_use_only_events_available_by_the_cutoff():
    tracking = {
        "home_ids": np.array(["H1", "H2"]),
        "away_ids": np.array(["A1"]),
        "event_time": np.array([1.0, 2.0, 3.0, 4.0]),
        "event_available_time": np.array([1.0, 2.0, 3.0, 9.0]),  # the last one is reported late
        "event_type": np.array(["Play", "Play", "TacklingGame", "ShotAtGoal"]),
        "event_attributes": np.array(
            [
                json.dumps({"Player": "H1", "Team": "HOME", "Evaluation": "successfullyCompleted"}),
                json.dumps({"Player": "H2", "Team": "HOME", "Evaluation": "unsuccessful"}),
                json.dumps({"Winner": "A1", "WinnerTeam": "AWAY", "PossessionChange": "true"}),
                json.dumps({"Player": "A1", "Team": "AWAY"}),
            ]
        ),
    }
    features = dict(zip(EVENT_FEATURES, event_features(event_table(tracking), cutoff_time=5.0, current=1)))
    assert features["e_events_10s"] == 3  # the shot is not available yet
    assert features["e_last_tackle"] == 1 and features["e_last_own"] == 0  # the away side won the tackle
    assert features["e_last_tackle_opp"] == 1 and sum(features[name] for name in fm.LAST_EVENT_FEATURES) == 1
    assert features["e_own_plays_10s"] == 2 and features["e_own_failed_plays_10s"] == 1
    assert features["e_opp_tackles_won_10s"] == 1 and features["e_possession_changes_10s"] == 1
    assert np.isclose(features["e_log_since_last"], np.log1p(2.0))
    before_tackle = dict(zip(EVENT_FEATURES, event_features(event_table(tracking), cutoff_time=2.5, current=1)))
    assert before_tackle["e_last_play_own"] == 1 and before_tackle["e_last_play_own_failed"] == 1  # H2's pass
    assert features["e_last_play_own_failed"] == 0 and features["e_last_play_opp_failed"] == 0  # a tackle last


def test_metrics_match_the_kit_on_a_small_case():
    truth = np.array([[1, 1, 2, 2], [2, 2, 2, 2]])
    predicted = np.array([[1, 1, 1, 1], [2, 2, 1, 2]])
    # home: 2 hits, 3 wrong -> F1 4 / 7; away: 3 hits, 3 wrong -> F1 6 / 9
    assert np.isclose(macro_f1(truth, predicted), (4 / 7 + 6 / 9) / 2)
    assert switch_count_mae(truth, predicted) == 1.5  # |1 - 0| and |0 - 2|


def test_assemble_sequence_flips_below_the_threshold():
    p_same = np.full(len(fm.GRID), 0.9)
    p_same[1] = 0.4  # the other side at 2 s only
    labels = fm.assemble_sequence(1, p_same, 2, threshold=0.5)
    assert (labels[:25] == 1).all() and (labels[25:50] == 2).all() and (labels[50:] == 1).all()
    assert (fm.assemble_sequence(1, p_same, 0, threshold=0.95) == 2).all()


def synthetic_table(rows: int) -> pd.DataFrame:
    """A training table with random features and targets, every row a cutoff of every kind (label and count models'
    training cutoffs, grader's window)."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(rows, len(fm.ALL_FEATURES))), columns=fm.ALL_FEATURES)
    table[fm.GEO_FEATURES[0]] += 1  # positions known
    for k in fm.GRID:
        table[f"same_{k}"] = (rng.random(rows) < 0.3 + 0.5 * (table["d_diff"] > 0)).astype(int)
    flags = {flag: True for flag in ("on_grid", "graders", "in_play_before")}
    return table.assign(label=rng.integers(1, 3, rows), n_switches=rng.poisson(2.8, rows), **flags)


def test_poisson_median_matches_scipy():
    for rate in (0.01, 0.5, 0.69, 0.7, 1.0, 2.84, 7.3, 20.0):
        assert fm.poisson_median(rate) == poisson.median(rate)


def test_fitted_weights_drive_the_model():
    table = synthetic_table(400)
    weights = possession.fit_weights(table, threshold=0.6)
    model = fm.ForecastModel(weights=weights)
    assert model.threshold == 0.6
    assert list(weights["labels_features"]) == possession.LABEL_FEATURES
    rows = table.head(50)
    counts = [model.switches(row) for row in rows.to_dict("records")]
    np.testing.assert_array_equal(possession.changes_per_window(possession.forecasts(weights, rows)), counts)


def test_switches_per_minute_count_only_known_labels_in_play():
    minute = 25 * 60
    labels = np.r_[np.ones(minute // 2), np.zeros(10), 2 * np.ones(minute // 2 - 10), np.ones(minute)]
    active = np.r_[np.ones(minute, dtype=bool), np.zeros(minute // 2, dtype=bool), np.ones(minute // 2, dtype=bool)]
    halves = {"firstHalf": {"possession": labels, "active": active}}
    # 1 -> 2 in play, then 2 -> 1 while the ball is dead (still a switch between frames in play); 1.5 min in play
    assert possession.switches_per_minute_in_play(halves) == pytest.approx(2 / 1.5)
