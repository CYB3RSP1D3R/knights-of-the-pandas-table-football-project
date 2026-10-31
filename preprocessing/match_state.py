"""Match clock, playing directions and score of a match read by data_loading.match.read_match."""
import warnings

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from floodlight import XY, Events, Pitch, Teamsheet

PERIODS = { # DFL GameSection -> (match minute at its kick-off, regular length in minutes)
    "firstHalf": (0, 45),
    "secondHalf": (45, 45),
    "firstHalfExtra": (90, 15),
    "secondHalfExtra": (105, 15),
}
OTHER = {"Home": "Away", "Away": "Home"}


def match_minutes(half: str, frames: int, framerate: float) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Whole match minute of every frame of `half` (the second half starts at minute 45, as on the match clock), and
    whether the frame lies in stoppage time (after the half's regular length). Frame 0 is the half's kick-off."""
    start, length = PERIODS[half]
    elapsed = np.arange(frames) / framerate / 60 # minutes since the kick-off
    return start + np.floor(elapsed).astype(int), elapsed >= length


def playing_direction(xy: XY, goalkeepers: list[int], pitch: Pitch) -> str:
    """"lr" if the team defends the goal at pitch.xlim[0] in this half, else "rl": the side where its goalkeepers
    (xIDs) stand on average, or its whole team if they were not tracked."""
    x = xy.x[:, goalkeepers] if goalkeepers and not np.isnan(xy.x[:, goalkeepers]).all() else xy.x
    return "lr" if np.nanmean(x) < pitch.center[0] else "rl"


def set_playing_directions(positions: dict[str, dict[str, XY]], teamsheets: dict[str, Teamsheet],
                           pitch: Pitch) -> None:
    """Set the `direction` of the home and away XY of every half, in place."""
    for teams in positions.values():
        for side, ts in teamsheets.items():
            goalkeepers = ts.teamsheet.loc[ts.teamsheet["position"] == "TW", "xID"].tolist()
            teams[side].direction = playing_direction(teams[side], goalkeepers, pitch)


def depth(xy: XY, pitch: Pitch) -> NDArray[np.float64]:
    """(frames, players) distance in m from the team's own goal line along the pitch (needs xy.direction)."""
    if xy.direction not in ("lr", "rl"):
        raise ValueError("xy.direction is not set: call set_playing_directions first")
    return xy.x - pitch.xlim[0] if xy.direction == "lr" else pitch.xlim[1] - xy.x


def goals(events: dict[str, dict[str, Events]]) -> pd.DataFrame:
    """One row per goal: half, gameclock (s since the half's kick-off) and side that scored, from floodlight's DFL
    events (any shot ending in SuccessfulShot, from open play, a free kick or a penalty; an OwnGoal counts for the
    other side). The tally is checked against the FinalResult of the last final whistle."""
    rows, final = [], None
    for half, teams in events.items():
        for side, ev in teams.items():
            table = ev.events
            scored = table["eID"].str.contains("SuccessfulShot") & (table["tID"].notna())
            own = table["eID"] == "OwnGoal"
            rows += [dict(half=half, gameclock=t, side=side) for t in table.loc[scored, "gameclock"]]
            rows += [dict(half=half, gameclock=t, side=OTHER[side]) for t in table.loc[own, "gameclock"]]
            whistle = table.loc[table["eID"] == "FinalWhistle", "qualifier"]
            final = next((q["FinalResult"] for q in whistle if "FinalResult" in q), final)
    table = pd.DataFrame(rows, columns=["half", "gameclock", "side"])
    table["order"] = table["half"].map(list(events).index)
    table = table.sort_values(["order", "gameclock"]).drop(columns="order").reset_index(drop=True)
    tally = f"{(table['side'] == 'Home').sum()}:{(table['side'] == 'Away').sum()}"
    if final is not None and tally != final:
        warnings.warn(f"goals found {tally} disagree with the final result {final}")
    return table


def score_difference(goal_table: pd.DataFrame, half: str, halves: list[str], frames: int,
                     framerate: float) -> NDArray[np.int64]:
    """(frames,) home goals minus away goals at every frame of `half`; a goal counts from its own frame on. `halves`
    lists the halves in playing order, so goals of earlier halves count throughout."""
    before = goal_table["half"].map(halves.index) < halves.index(half)
    now = goal_table[goal_table["half"] == half]
    sign = {"Home": 1, "Away": -1}
    diff = np.full(frames, sum(goal_table.loc[before, "side"].map(sign)), dtype=int)
    for clock, side in zip(now["gameclock"], now["side"]):
        diff[min(max(round(clock * framerate), 0), frames):] += sign[side]
    return diff
