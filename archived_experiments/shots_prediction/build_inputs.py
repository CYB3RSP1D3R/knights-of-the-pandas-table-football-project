"""Write each half of the six matches in the spec's input format (the fields event_model reads), from the raw DFL
files read with floodlight, to experiments/shot_comparison/inputs/<match>_<half>.npz.

Run from the repository root: PYTHONPATH=. python3 archived_experiments/shots_prediction/build_inputs.py
"""

from pathlib import Path

import numpy as np

from data_loading.match import read_match
from data_loading.util import DATA_FOLDER, match_ids

OUT = Path("experiments") / "shot_comparison" / "inputs"
FIRST_FRAME = {"firstHalf": 10000, "secondHalf": 100000}  # DFL frame numbers at the start of each half
FRAMERATE = 25


def player_ids(teamsheet) -> np.ndarray:
    """(players,) DFL person IDs in the order of the XY columns (xID)."""
    table = teamsheet.teamsheet.sort_values("xID")
    return np.array(table["pID"], dtype=str)


def half_fields(match_data, half: str) -> dict:
    """One half in the spec's format, as far as event_model reads it."""
    teams = match_data.positions[half]
    home, away = (teams[side].xy.reshape(len(teams[side]), -1, 2) for side in ("Home", "Away"))
    possession = np.nan_to_num(match_data.possession[half].code).astype(np.int8)
    frames = len(home)
    return {
        "home": home,
        "away": away,
        "home_ids": player_ids(match_data.teamsheets["Home"]),
        "away_ids": player_ids(match_data.teamsheets["Away"]),
        "ball": teams["Ball"].xy[:, :2],
        "possession": np.where(np.isin(possession, (1, 2)), possession, 0).astype(np.int8),
        "active": match_data.ballstatus[half].code == 1,
        "time": np.arange(frames) / FRAMERATE,
        "frame": FIRST_FRAME[half] + np.arange(frames),
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for match in match_ids(DATA_FOLDER):
        match_data = read_match(match, DATA_FOLDER, download=False)
        for half in ("firstHalf", "secondHalf"):
            np.savez(OUT / f"{match}_{half}.npz", **half_fields(match_data, half))
        print(match, "written", flush=True)
