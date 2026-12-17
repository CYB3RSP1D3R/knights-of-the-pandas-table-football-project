"""Our matches in the course kit's input format (forecast_specifications.md), built from the raw DFL files, so that the
possession forecast is trained and validated on what the grader sends: raw positions (not cleaned or smoothed), the
possession flag, the ball status and the events with the kit's timing.

    halves = match_halves("J03WMX")       # {"firstHalf": fields, "secondHalf": fields}
    halves = match_halves("PFF-10502")    # a PFF FC game, read by data_loading.pff

The kit's timing of an event, checked against the public match: seconds from the half's first tracking frame, at a
shot's CalculatedTimestamp and at any other event's EventTime; every event is available from its EventTime.
"""

import json
import mmap
import re
import xml.etree.ElementTree as ElementTree
from datetime import datetime
from os import PathLike
from pathlib import Path

import numpy as np

from data_loading import pff
from data_loading.match import read_match
from data_loading.util import DATA_FOLDER, write_atomically, xml

CACHE = Path("outputs") / "cache"
FRAMERATE = 25
HALVES = ("firstHalf", "secondHalf")
BALL_ID = "DFL-OBJ-0000XT"
EVENT_FIELDS = ("event_time", "event_available_time", "event_type", "event_attributes", "event_id")


def match_halves(match: str, data_folder: PathLike = DATA_FOLDER, cache: PathLike = CACHE) -> dict[str, dict]:
    """{half: fields} of `match` ("J03WMX" or "DFL-MAT-J03WMX", or a PFF game "PFF-10502", read from data_folder/pff)
    in the kit's format: home, away (frames, players, 2) with the players who appear in the half, in teamsheet order;
    home_ids, away_ids; ball (frames, 2); possession (1 home, 2 away, 0 unknown); active; time (s from the half's
    first frame); the EVENT_FIELDS of the half; and, for PFF, pitch_bounds. Cached in `cache` as one npz per match."""
    match = match.removeprefix("DFL-MAT-")
    cached = Path(cache) / f"possession_kit_{match}.npz"
    if not cached.exists():
        if match.startswith(pff.PREFIX):
            halves = pff.read_halves(match, Path(data_folder) / pff.FOLDER.name)
        else:
            halves = read_halves(match, data_folder)
        arrays = {f"{half}/{name}": value for half in halves for name, value in halves[half].items()}
        write_atomically(cached, lambda file: np.savez_compressed(file, **arrays))
    with np.load(cached, allow_pickle=False) as stored:
        return {
            half: {name.split("/")[1]: stored[name] for name in stored.files if name.startswith(half)}
            for half in HALVES
        }


def read_halves(match: str, data_folder: PathLike = DATA_FOLDER) -> dict[str, dict]:
    """The fields of match_halves, read from the raw XML files of `match`."""
    match_data = read_match(match, data_folder)
    positions_file, events_file = xml("positions_raw", match, data_folder), xml("events_raw", match, data_folder)
    origins = half_origins(positions_file)
    halves = {}
    for half in HALVES:
        teams = match_data.positions[half]
        frames = len(teams["Ball"])
        fields = {
            "ball": teams["Ball"].xy.reshape(frames, 2),
            "possession": np.nan_to_num(match_data.possession[half].code).astype(np.int8),
            "active": match_data.ballstatus[half].code == 1,
            "time": np.arange(frames) / FRAMERATE,
        }
        for side in ("Home", "Away"):
            players = teams[side].xy.reshape(frames, -1, 2)
            on_pitch = ~np.isnan(players[..., 0]).all(axis=0)
            ids = match_data.teamsheets[side].teamsheet.sort_values("xID")["pID"].to_numpy(str)
            fields[side.lower()] = players[:, on_pitch]
            fields[f"{side.lower()}_ids"] = ids[on_pitch]
        fields |= half_events(events_file, origins[half], frames / FRAMERATE)
        halves[half] = fields
    return halves


def half_origins(positions_file: PathLike) -> dict[str, datetime]:
    """{half: timestamp of the ball's first frame}: the origin of the kit's `time` and `event_time`."""
    origins = {}
    with open(positions_file, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as text:
        for half in HALVES:
            pattern = rf'<FrameSet GameSection="{half}"[^>]*PersonId="{BALL_ID}"[^>]*>\s*<Frame N="\d+" T="([^"]+)"'
            origins[half] = datetime.fromisoformat(re.search(pattern.encode(), text).group(1).decode())
    return origins


def half_events(events_file: PathLike, origin: datetime, duration_s: float) -> dict[str, np.ndarray]:
    """The EVENT_FIELDS of the events between `origin` and `duration_s` later, in the file's order, as the kit gives
    them: the type is the event's first element, the attributes that element's attributes as JSON. DFL's Delete
    records are left out, as the kit leaves them out."""
    rows = []
    for event in ElementTree.parse(events_file).getroot().iter("Event"):
        if not len(event) or event[0].tag == "Delete":
            continue
        element = event[0]
        reported = (datetime.fromisoformat(event.attrib["EventTime"]) - origin).total_seconds()
        calculated = event.get("CalculatedTimestamp") if element.tag == "ShotAtGoal" else None
        happened = (datetime.fromisoformat(calculated) - origin).total_seconds() if calculated else reported
        if 0 <= happened <= duration_s:
            rows.append(
                (happened, max(reported, happened), element.tag, json.dumps(element.attrib), event.get("EventId"))
            )
    columns = list(zip(*rows)) if rows else [[]] * len(EVENT_FIELDS)
    types = (float, float, str, str, str)
    return {name: np.array(column, dtype=kind) for name, column, kind in zip(EVENT_FIELDS, columns, types)}
