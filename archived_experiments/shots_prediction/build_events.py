"""Write the events of each half of the six matches in the spec's input format to
experiments/shot_comparison/inputs/<match>_<half>_events.npz, as the public data builds them from the raw DFL files:
- every event except the Delete placeholders and those before the half's first frame;
- event_time: for a shot the tracking-aligned CalculatedFrame (or CalculatedTimestamp) if it has one, else EventTime;
- event_available_time: the later of event_time and EventTime, the moment the annotation exists;
both in seconds since the half's first tracking frame.

Run from the repository root: PYTHONPATH=. python3 archived_experiments/shots_prediction/build_events.py
"""

import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

from data_loading.util import DATA_FOLDER, match_ids, xml

OUT = Path("experiments") / "shot_comparison" / "inputs"
FIRST_FRAME = {"firstHalf": 10000, "secondHalf": 100000}  # DFL frame numbers at the start of each half
FRAMERATE = 25
TRACKING_ALIGNED_TYPE = "ShotAtGoal"  # the only type whose time the public data takes from the tracking


def half_origins(positions_file: str) -> dict[str, datetime]:
    """The timestamp of each half's first tracking frame, read from the raw positions file."""
    origins = {}
    with open(positions_file) as lines:
        for line in lines:
            for half, frame in FIRST_FRAME.items():
                if half not in origins and f'<Frame N="{frame}" ' in line:
                    origins[half] = datetime.fromisoformat(re.search(r' T="([^"]+)"', line).group(1))
            if len(origins) == len(FIRST_FRAME):
                return origins
    raise ValueError(f"First frames not found in {positions_file}")


def event_times(event: ET.Element, origins: dict[str, datetime]) -> tuple[str, float, float]:
    """The half of an event, its time and the time it becomes available, in seconds since that half's origin."""
    annotated = datetime.fromisoformat(event.get("EventTime"))
    half = "secondHalf" if annotated >= origins["secondHalf"] else "firstHalf"
    annotated_s = (annotated - origins[half]).total_seconds()
    if event[0].tag != TRACKING_ALIGNED_TYPE:
        happened_s = annotated_s
    elif event.get("CalculatedFrame") is not None:
        frame = int(event.get("CalculatedFrame"))
        half = "secondHalf" if frame >= FIRST_FRAME["secondHalf"] else "firstHalf"
        happened_s = (frame - FIRST_FRAME[half]) / FRAMERATE
        annotated_s = (annotated - origins[half]).total_seconds()
    elif event.get("CalculatedTimestamp") is not None:
        happened_s = (datetime.fromisoformat(event.get("CalculatedTimestamp")) - origins[half]).total_seconds()
    else:
        happened_s = annotated_s
    return half, happened_s, max(happened_s, annotated_s)


def half_events(events_file: str, origins: dict[str, datetime]) -> dict[str, dict]:
    """{half: the spec's event fields}, ordered by event time."""
    rows = {half: [] for half in FIRST_FRAME}
    for event in ET.parse(events_file).getroot().iter("Event"):
        kind = event[0].tag
        if kind == "Delete":
            continue
        half, happened_s, available_s = event_times(event, origins)
        if happened_s < 0:
            continue
        rows[half].append((happened_s, available_s, kind, event.get("EventId")))
    fields = {}
    for half, half_rows in rows.items():
        happened, available, kinds, ids = zip(*sorted(half_rows))
        fields[half] = {
            "event_time": np.array(happened),
            "event_available_time": np.array(available),
            "event_type": np.array(kinds, dtype=str),
            "event_id": np.array(ids, dtype=str),
        }
    return fields


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for match in match_ids(DATA_FOLDER):
        origins = half_origins(xml("positions_raw", match, DATA_FOLDER))
        for half, fields in half_events(xml("events_raw", match, DATA_FOLDER), origins).items():
            np.savez(OUT / f"{match}_{half}_events.npz", **fields)
        print(match, "written", flush=True)
