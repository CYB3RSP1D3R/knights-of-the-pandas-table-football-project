"""Checks of the shot model's training (pipelines/shots.py) on a synthetic half."""

import numpy as np

from pipelines import shots
from tests.test_event_model import synthetic_half

FRAMERATE = shots.em.FRAMERATE


def kit_half(seconds: int, shots_at_s: list[float]) -> dict:
    """synthetic_half of `seconds` in the kit's format, the ball out of play at 50-60 s, with shots at `shots_at_s`."""
    fields = synthetic_half(seconds * FRAMERATE)
    fields["active"][50 * FRAMERATE : 60 * FRAMERATE] = False
    fields["event_time"] = np.array(shots_at_s, dtype=float)
    fields["event_type"] = np.array(["ShotAtGoal"] * len(shots_at_s), dtype=str)
    return {name: value for name, value in fields.items() if name not in ("frame", "cutoff_time")}


def test_cutoffs_every_5_s_with_30_s_before_and_after_and_the_ball_in_play():
    seconds = shots.cutoffs(kit_half(120, [])) / FRAMERATE
    assert seconds.tolist() == [30, 35, 40, 45, 60, 65, 70, 75, 80, 85]


def test_the_target_is_a_shot_in_the_30_s_after_the_cutoff():
    rows = shots.half_rows(kit_half(120, [35.0, 100.0]), "firstHalf")
    assert dict(zip(rows["cutoff"] // FRAMERATE, rows[shots.TARGET])) == {
        30: 1,  # the shot at 35 s
        35: 0,  # a shot at the cutoff itself is not after it
        40: 0,
        45: 0,
        60: 0,
        65: 0,
        70: 1,  # 100 s is exactly 30 s after
        75: 1,
        80: 1,
        85: 1,
    }
    assert set(shots.NUMERIC + shots.CATEGORICAL) <= set(rows.columns)
    assert (rows["half"] == "firstHalf").all() and (rows["match_minute_proxy"].iloc[1] == 5 / 60)


def test_saved_weights_give_the_fitted_pipelines_probabilities(tmp_path):
    rows = shots.half_rows(kit_half(240, [45.0, 130.0, 200.0]), "firstHalf")
    rows = rows.assign(match="TEST")
    folder = shots.save_weights(rows, tmp_path)
    with np.load(folder / shots.em.WEIGHTS_FILE) as saved:
        assert saved["trained_on"].tolist() == ["TEST"]
    probabilities = shots.saved_probabilities(folder, rows)
    expected = shots.fitted_model(rows).predict_proba(rows[shots.NUMERIC + shots.CATEGORICAL])[:, 1]
    assert np.allclose(probabilities, expected, atol=1e-9)
