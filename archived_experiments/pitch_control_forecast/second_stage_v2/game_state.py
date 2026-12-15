"""Candidate 5: the game state from the events of the current half (the kit gives no earlier half), each event used
only from its event_available_time on. A goal is read from the kick-off after it (the side kicking off conceded);
the half's opening kick-off is not a goal. Features: the goal difference in the half, the time since the last goal and
who scored it, the time into the half, cards and substitutions per side. Which half it is stays out: the opening
kick-off of a second half is missing in some matches."""

import json

import numpy as np

from pitch_control_forecast.fields import FRAMERATE
from pipelines.possession_data import match_halves

import phase_of_play

CAP_S = phase_of_play.CAP_S
FEATURES = [
    "goal difference in half",
    "since goal",
    "last goal by",
    "minutes into half",
    "red cards difference",
    "yellow cards difference",
    "home since substitution",
    "away since substitution",
    "substitutions difference",
]


def state_events(fields: dict) -> dict[str, np.ndarray]:
    """The half's goals, half starts, cards and substitutions, sorted by availability: when available, what
    ("goal", "half start", "red", "yellow", "substitution") and for whom (+1 home, -1 away; a goal's scorer)."""
    sides = phase_of_play.team_sides(fields)
    last_frame = len(fields["possession"]) - 1
    rows = []
    for available, kind, attributes in zip(
        fields["event_available_time"], fields["event_type"], fields["event_attributes"]
    ):
        attributes = json.loads(attributes)
        if kind == "KickOff":
            available = available + 1  # its side is the tracked possession a second later
            kicking = {1: 1, 2: -1}.get(int(fields["possession"][min(int(available * FRAMERATE), last_frame)]), 0)
            what = "half start" if "GameSection" in attributes or available < 5 else "goal"
            rows.append((available, what, -kicking))
        elif kind == "Caution":
            what = "red" if attributes.get("CardColor") in ("red", "yellowRed") else "yellow"
            rows.append((available, what, sides.get(attributes.get("Team"), 0)))
        elif kind == "Substitution":
            rows.append((available, "substitution", sides.get(attributes.get("Team"), 0)))
    rows.sort(key=lambda row: row[0])
    available, what, side = zip(*rows) if rows else ((), (), ())
    return {"available": np.array(available, float), "what": np.array(what, str), "side": np.array(side, int)}


def half_features(events: dict, cutoffs: np.ndarray) -> np.ndarray:
    """(cutoffs, FEATURES) at `cutoffs` (frames) of one half."""
    now = cutoffs / FRAMERATE
    known = events["available"][None, :] <= now[:, None]  # (cutoffs, events): small, a few dozen events a half

    def total(what: str) -> np.ndarray:
        return (known * ((events["what"] == what) * events["side"])).sum(axis=1)

    goals = events["what"] == "goal"
    columns = {
        "goal difference in half": total("goal"),
        "since goal": phase_of_play.since(events["available"][goals], now),
        "last goal by": phase_of_play.latest_of(events["available"][goals], events["side"][goals], now, 0),
        "minutes into half": now / 60,
        "red cards difference": total("red"),
        "yellow cards difference": total("yellow"),
        "substitutions difference": total("substitution"),
    }
    for side, sign in (("home", 1), ("away", -1)):
        chosen = (events["what"] == "substitution") & (events["side"] == sign)
        columns[f"{side} since substitution"] = phase_of_play.since(events["available"][chosen], now)
    return np.column_stack([columns[name] for name in FEATURES]).astype(float)


def feature_table(halves: dict, data: dict) -> np.ndarray:
    """(data rows, FEATURES) at every row of the graph data (match, half, cutoff)."""
    table = np.full((len(data["match"]), len(FEATURES)), np.nan)
    for match in np.unique(data["match"]):
        kit = match_halves(match.removeprefix("DFL-MAT-"))
        for half in np.unique(data["half"][data["match"] == match]):
            rows = np.flatnonzero((data["match"] == match) & (data["half"] == half))
            fields = kit[half] | {"possession": halves[match, half]["possession"]}
            table[rows] = half_features(state_events(fields), data["cutoff"][rows])
    return table
