"""One match read with floodlight's DFL readers, downloaded first if its files are missing."""

from typing import NamedTuple

from floodlight import XY, Code, Events, Pitch, Teamsheet
from floodlight.io.dfl import read_event_data_xml, read_position_data_xml

from data_loading.util import DATA_FOLDER, DRIVE_FOLDER_URL, PathLike, download_files, xml


class Match(NamedTuple):
    """Outputs of read_position_data_xml and read_event_data_xml; unpacks like the tuple they return."""

    positions: dict[str, dict[str, XY]]  # half -> "Home" / "Away" / "Ball" -> XY
    possession: dict[str, Code]  # half -> 1 = home, 2 = away
    ballstatus: dict[str, Code]  # half -> 1 = alive, 0 = dead
    teamsheets: dict[str, Teamsheet]  # "Home" / "Away", with the xID of each player's XY columns
    pitch: Pitch
    events: dict[str, dict[str, Events]]  # half -> "Home" / "Away" -> Events


def read_match(match: str, data_folder: PathLike = DATA_FOLDER, download: bool = True) -> Match:
    """Read `match` ("DFL-MAT-J03WPY" or "J03WPY") from `data_folder`; if `download`, missing files are fetched
    from the team's Drive folder first."""
    try:
        info = xml("matchinformation", match, data_folder)
        positions_file, events_file = xml("positions_raw", match, data_folder), xml("events_raw", match, data_folder)
    except FileNotFoundError:
        if not download:
            raise
        download_files(DRIVE_FOLDER_URL, data_folder, match=match.removeprefix("DFL-MAT-"))
        return read_match(match, data_folder, download=False)
    positions, possession, ballstatus, teamsheets, pitch = read_position_data_xml(positions_file, info)
    events, _, _ = read_event_data_xml(events_file, info, teamsheets["Home"], teamsheets["Away"])
    return Match(positions, possession, ballstatus, teamsheets, pitch, events)
