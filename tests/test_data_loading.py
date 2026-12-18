"""Checks of the shared data helpers (data_loading.util) and of the PFF conversion (data_loading.pff) on small cases."""

import argparse
import json

import numpy as np
import pytest

from data_loading import pff
from data_loading.util import KINDS, Progress, match_ids, write_atomically
from pipelines.common import matches


def write_match(folder, match):
    folder.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        (folder / f"DFL_{kind}_{match}.xml").write_text("<x/>")


def test_match_ids_keep_the_held_out_folder_apart(tmp_path):
    write_match(tmp_path, "DFL-MAT-AAAAAA")
    write_match(tmp_path / "test_match", "DFL-MAT-BBBBBB")
    assert match_ids(tmp_path) == ["DFL-MAT-AAAAAA"]
    assert match_ids(tmp_path, held_out=True) == ["DFL-MAT-BBBBBB"]


def test_pipelines_refuse_to_be_given_the_held_out_match(tmp_path):
    write_match(tmp_path, "DFL-MAT-AAAAAA")
    write_match(tmp_path / "test_match", "DFL-MAT-BBBBBB")
    assert matches(argparse.Namespace(data_folder=tmp_path, matches=None)) == ["DFL-MAT-AAAAAA"]
    with pytest.raises(SystemExit, match="held-out"):
        matches(argparse.Namespace(data_folder=tmp_path, matches=["DFL-MAT-AAAAAA", "BBBBBB"]))


def test_write_atomically_leaves_the_old_file_if_writing_fails(tmp_path):
    path = tmp_path / "weights.npz"
    write_atomically(path, lambda file: np.savez(file, a=np.arange(3)))
    with pytest.raises(RuntimeError):
        write_atomically(path, lambda file: (file.write(b"half"), (_ for _ in ()).throw(RuntimeError())))
    with np.load(path) as saved:
        assert saved["a"].tolist() == [0, 1, 2]
    assert sorted(item.name for item in tmp_path.iterdir()) == ["weights.npz", "weights.npz.part"]


def test_progress_estimates_the_time_left_from_the_computed_steps_only(capsys, monkeypatch):
    clock = iter([0.0, 600.0, 600.0, 1200.0])
    monkeypatch.setattr("data_loading.util.time.monotonic", lambda: next(clock))
    progress = Progress("matches", 4)
    progress.step("A")
    progress.step("B", computed=False)
    progress.step("C")
    assert capsys.readouterr().out.splitlines() == [
        "matches 1/4: A, about 30 min left",
        "matches 2/4: B, about 20 min left",
        "matches 3/4: C, about 10 min left",
    ]


def test_kit_frames_take_the_last_frame_before_and_mark_gaps_out_of_play():
    columns = {
        "time": [0.0, 0.03, 0.07, 0.5],  # nothing between 0.07 and 0.5 s
        "ball": [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
        "home": [{7: (1.0, 1.0)}, {7: (1.0, 1.0)}, {7: (2.0, 1.0)}, {7: (3.0, 1.0)}],
        "away": [{}, {}, {9: (5.0, 5.0)}, {9: (5.0, 5.0)}],
        "possession": [1, 1, 2, 2],
        "active": [True, True, True, True],
    }
    fields = pff.kit_frames(columns, {("home", 7): "123", ("away", 9): "456"})
    assert fields["time"].tolist() == [0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32, 0.36, 0.4, 0.44, 0.48]
    assert fields["ball"][:4, 0].tolist() == [0.0, 1.0, 2.0, 2.0]
    gap = (fields["time"] > 0.07 + pff.MAX_GAP_S) & (fields["time"] < 0.5)
    assert np.isnan(fields["ball"][gap]).all() and not fields["active"][gap].any() and fields["active"][~gap].all()
    assert fields["possession"].tolist() == [1, 1] + [2] * 11
    assert fields["home_ids"].tolist() == ["123"] and fields["away_ids"].tolist() == ["456"]
    assert np.isnan(fields["away"][:2]).all() and fields["away"][2, 0].tolist() == [5.0, 5.0]


def test_pff_events_get_dfl_names_and_the_attributes_event_table_reads():
    teams = {"11": "1", "12": "1", "21": "2"}

    def event(possession_type, **fields):
        possession = {"possessionEventType": possession_type} | fields
        return {"gameEvents": {"teamId": 1, "playerId": 11, "setpieceType": "O"}, "possessionEvents": possession}

    assert pff.dfl_events(event("PA", passerPlayerId=11.0, passOutcomeType="D"), teams) == [
        ("Play", {"Player": "11", "Team": "1", "Evaluation": "unsuccessful"})
    ]
    assert pff.dfl_events(event("CH", challengeWinnerPlayerId=21), teams) == [
        ("TacklingGame", {"Winner": "21", "WinnerTeam": "2", "PossessionChange": "true"})
    ]
    assert pff.dfl_events(event("IT"), teams) == []
    free_kick = event("PA", passerPlayerId=12, passOutcomeType="C")
    free_kick["gameEvents"]["setpieceType"] = "F"
    free_kick["fouls"] = {"foulType": "S", "finalCulpritPlayerId": 21}
    assert [kind for kind, _ in pff.dfl_events(free_kick, teams)] == ["FreeKick", "Play", "Foul"]


def test_only_the_latest_events_of_each_game_are_downloaded():
    listed = [
        ("a", "Metadata/1.json"),
        ("b", "Event Data/March 14, 2025/1.json"),
        ("c", "Event Data/May 1, 2025/1.json"),
        ("d", "Event Data/March 14, 2025/2.json"),
        ("e", "Event Data/PFF FC Event Data Specification v2.5.pdf"),
        ("f", "PFF FC Change Log"),
    ]
    assert sorted(file_id for file_id, _ in pff.wanted_files(listed)) == ["a", "c", "d"]


def test_a_converted_pff_game_has_the_kits_fields(data_folder):
    folder = data_folder / "pff"
    if not pff.game_ids(folder):
        pytest.skip(f"no PFF game in {folder}")
    halves = pff.read_halves(pff.game_ids(folder)[0], folder)
    for fields in halves.values():
        frames = len(fields["time"])
        assert fields["home"].shape[:2] == (frames, len(fields["home_ids"])) and fields["ball"].shape == (frames, 2)
        assert set(np.unique(fields["possession"][fields["active"]])) <= {1, 2}
        assert {json.loads(text).get("Player") for text in fields["event_attributes"]} & set(fields["home_ids"])


def test_kick_off_times_fall_back_to_the_kick_off_events():
    events = [
        {"gameEvents": {"gameEventType": "FIRSTKICKOFF", "period": 1}, "startTime": 100.0},
        {"gameEvents": {"gameEventType": "OTB", "period": 1}, "startTime": 101.0},
        {"gameEvents": {"gameEventType": "SECONDKICKOFF", "period": 2}, "startTime": 3000.0},
    ]
    assert pff.kick_off_times({"startPeriod1": 99.0, "startPeriod2": None}, events) == {1: 99.0, 2: 3000.0}
    with pytest.raises(ValueError):
        pff.kick_off_times({"startPeriod1": None}, events[1:])
