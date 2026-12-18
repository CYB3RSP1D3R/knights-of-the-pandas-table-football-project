"""PFF FC's FIFA World Cup 2022 games (Gradient Sports; free after signing up, not to be shared on) in the course kit's
format, so that the models can train on them as well as on our DFL matches.

    python3 main.py download-pff --url <the Drive folder link PFF sends after signing up>
    halves = read_halves("10502")  # {"firstHalf": fields, "secondHalf": fields}, as possession_data.match_halves

Each half is turned into the kit's fields as follows (extra time and penalty shoot-outs are left out):
- 25 frames per second from PFF's 29.97: each frame takes the last PFF frame at or before its time; a frame more than
  MAX_GAP_S after it (video missing) has no positions and the ball out of play;
- positions: PFF's smoothed players and ball, in metres from the pitch's centre as DFL's; players are named by their
  roster IDs, found through their shirt numbers;
- possession: the side of the player in control of the ball in PFF's last on-the-ball event (at first, the kick-off's);
- ball in play: from a kick-off or an on-the-ball event until the ball goes out (whistles included) or the half ends,
  as kloppy reads it;
- events: PFF's events with DFL's names and attributes, as forecast_model.event_table reads them (EVENT_TYPES,
  SET_PIECES and fouls; receptions and carries have no DFL counterpart and are left out); times in seconds from the
  half's kick-off;
- pitch_bounds from the stadium's pitch.

The files are those of PFF's Drive folder: Metadata/, Rosters/, Event Data/<date>/ (the latest for each game) and
Tracking Data/.
"""

import bz2
import json
import re
from datetime import datetime
from pathlib import Path

import gdown
import numpy as np

from data_loading.util import DATA_FOLDER, PathLike, Progress

FOLDER = Path(DATA_FOLDER) / "pff"
PREFIX = "PFF-"  # match IDs of PFF games, e.g. "PFF-10502"
HALVES = {1: "firstHalf", 2: "secondHalf"}
FRAMERATE = 25
MAX_GAP_S = 0.2
DEAD = ("OUT", "END")
ALIVE = (
    "FIRSTKICKOFF",
    "SECONDKICKOFF",
    "OTB",
)  # game events after which the ball is in play; they also set possession
EVENT_TYPES = {  # PFF's possession event type: DFL's type, the field of the player who acted, the field of the outcome
    "PA": ("Play", "passerPlayerId", "passOutcomeType"),
    "CR": ("Play", "crosserPlayerId", "crossOutcomeType"),
    "SH": ("ShotAtGoal", "shooterPlayerId", None),
    "CL": ("OtherBallAction", "clearerPlayerId", None),
    "RE": ("OtherBallAction", "rebounderPlayerId", None),
    "TC": ("OtherBallAction", "touchPlayerId", None),
    "CH": ("TacklingGame", "challengeWinnerPlayerId", None),
}
COMPLETE, FAILED = ("C",), ("B", "D", "O")  # pass outcomes: complete; blocked, intercepted or out of play
SET_PIECES = {"T": "ThrowIn", "F": "FreeKick", "G": "GoalKick", "C": "CornerKick", "K": "KickOff", "P": "Penalty"}
EVENT_FIELDS = ("event_time", "event_available_time", "event_type", "event_attributes", "event_id")
TOP_FOLDERS = ("Metadata", "Rosters", "Tracking Data")  # read whole; Event Data only from its latest dated folder
DEFAULT_PITCH_M = (105.0, 68.0)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def download(url: str, folder: PathLike = FOLDER) -> None:
    """Download the files read_halves reads from PFF's Drive folder at `url` into `folder`, laid out as in the Drive.
    Files already there are skipped and an interrupted one is resumed, so the download can be run again after a stop:
    gdown writes to <name>.part and renames it only once complete."""
    folder = Path(folder)
    wanted = wanted_files(drive_files(url))
    missing = [(file_id, path) for file_id, path in wanted if not (folder / path).exists()]
    print(f"PFF: {len(wanted)} files, {len(wanted) - len(missing)} downloaded already", flush=True)
    progress = Progress("PFF files", len(missing))
    for file_id, path in missing:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=file_id, output=str(folder / path), quiet=True, resume=True)
        progress.step(path)


def drive_files(url: str) -> list[tuple[str, str]]:
    """(file ID, path in the folder) of every file under the Drive folder at `url`, listed without downloading."""
    # gdown.download_folder stops at the folder's Google Doc, which it cannot download, so its private listing
    # helpers are called directly (written for gdown 6.4; a newer gdown may rename them)
    from gdown.download import _get_session
    from gdown.download_folder import _download_and_parse_google_drive_link, _get_directory_structure

    folder_id = re.search(r"folders/([\w-]+)", url).group(1)
    session, _ = _get_session(proxy=None, use_cookies=True, user_agent=USER_AGENT, cookies_file=None)
    root = _download_and_parse_google_drive_link(
        sess=session, folder_id=folder_id, quiet=True, verify=True, timeout=None
    )
    listed = _get_directory_structure(gdrive_file=root, previous_path="")
    return [(file.id, path) for file, path in listed if file is not None]


def wanted_files(listed: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The files of `listed` (drive_files) that read_halves reads: those of TOP_FOLDERS, and each game's events from
    the latest dated folder of Event Data that has them."""
    wanted, latest_events = [], {}
    for file_id, path in listed:
        parts = Path(path).parts
        if len(parts) == 2 and parts[0] in TOP_FOLDERS and parts[1].endswith((".json", ".jsonl.bz2")):
            wanted.append((file_id, path))
        elif len(parts) == 3 and parts[0] == "Event Data" and parts[2].endswith(".json"):
            date = folder_date(parts[1])
            if parts[2] not in latest_events or date > latest_events[parts[2]][0]:
                latest_events[parts[2]] = (date, file_id, path)
    return wanted + [(file_id, path) for _, file_id, path in latest_events.values()]


def folder_date(name: str) -> datetime:
    """The date of an Event Data folder named like "May 1, 2025"; the earliest date for other names."""
    try:
        return datetime.strptime(name, "%B %d, %Y")
    except ValueError:
        return datetime.min


def game_ids(folder: PathLike = FOLDER) -> list[str]:
    """Sorted match IDs ("PFF-<game>") of the games in `folder` with all four files."""
    tracking = Path(folder) / "Tracking Data"
    games = [path.name.removesuffix(".jsonl.bz2") for path in tracking.glob("*.jsonl.bz2")]
    complete = [game for game in games if all(path.exists() for path in game_files(game, folder).values())]
    return sorted(f"{PREFIX}{game}" for game in complete)


def game_files(game: str, folder: PathLike = FOLDER) -> dict[str, Path]:
    """{kind: path} of the metadata, roster, events (from the latest dated folder that has them) and tracking of
    `game` ("10502" or "PFF-10502")."""
    game, folder = game.removeprefix(PREFIX), Path(folder)
    dated = sorted((folder / "Event Data").glob(f"*/{game}.json"), key=lambda path: folder_date(path.parent.name))
    return {
        "metadata": folder / "Metadata" / f"{game}.json",
        "roster": folder / "Rosters" / f"{game}.json",
        "events": dated[-1] if dated else folder / "Event Data" / f"{game}.json",
        "tracking": folder / "Tracking Data" / f"{game}.jsonl.bz2",
    }


def read_halves(game: str, folder: PathLike = FOLDER) -> dict[str, dict]:
    """{half: fields} of `game` ("10502" or "PFF-10502") in the kit's format, as possession_data.match_halves gives
    them, with pitch_bounds."""
    files = game_files(game, folder)
    metadata = json.loads(files["metadata"].read_text())
    metadata = metadata[0] if isinstance(metadata, list) else metadata
    roster = json.loads(files["roster"].read_text())
    sides = {identifier(metadata["homeTeam"]["id"]): "home", identifier(metadata["awayTeam"]["id"]): "away"}
    shirts = {
        (sides[identifier(item["team"]["id"])], int(item["shirtNumber"])): identifier(item["player"]["id"])
        for item in roster
    }
    teams = {identifier(item["player"]["id"]): identifier(item["team"]["id"]) for item in roster}
    events = json.loads(files["events"].read_text())
    kick_offs = kick_off_times(metadata, events)
    frames = tracking_frames(files["tracking"], kick_offs)
    bounds = pitch_bounds(metadata)
    halves = {}
    for period, half in HALVES.items():
        fields = kit_frames(frames[period], shirts)
        duration_s = len(fields["time"]) / FRAMERATE
        fields |= half_events(events, period, kick_offs[period], duration_s, teams)
        halves[half] = fields | {"pitch_bounds": bounds}
    return halves


def identifier(value) -> str | None:
    """A PFF ID (an int, a float or a string) as a string of digits; None stays None."""
    return None if value is None else str(int(float(value)))


def kick_off_times(metadata: dict, events: list[dict]) -> dict[int, float]:
    """{period: video time (s) of its kick-off} of each half in HALVES: the metadata's startPeriod, or, where it is
    missing, the time of the half's kick-off event (the two are equal where both are given)."""
    kick_off_events = {
        event["gameEvents"].get("period"): event.get("startTime")
        for event in reversed(events)
        if event["gameEvents"].get("gameEventType") in ("FIRSTKICKOFF", "SECONDKICKOFF")
    }
    kick_offs = {}
    for period in HALVES:
        kick_off = metadata.get(f"startPeriod{period}")
        kick_offs[period] = kick_off if kick_off is not None else kick_off_events.get(period)
        if kick_offs[period] is None:
            raise ValueError(f"no kick-off time for period {period} in the metadata or the events")
    return kick_offs


def pitch_bounds(metadata: dict) -> np.ndarray:
    """[x min, x max, y min, y max] (m) of the game's pitch, centred on (0, 0)."""
    pitches = (metadata.get("stadium") or {}).get("pitches") or [{}]
    length, width = pitches[0].get("length") or DEFAULT_PITCH_M[0], pitches[0].get("width") or DEFAULT_PITCH_M[1]
    return np.array([-length / 2, length / 2, -width / 2, width / 2], dtype=float)


def tracking_frames(path: PathLike, kick_offs: dict[int, float]) -> dict[int, dict[str, list]]:
    """{period: columns} of PFF's frames of each half in HALVES: time (s from the half's kick-off, at video time
    kick_offs[period]), ball (x, y),
    home and away ({shirt: (x, y)}), possession (1 home, 2 away, 0 not known yet) and active, the last two after
    the frame's game event."""
    frames = {
        period: {name: [] for name in ("time", "ball", "home", "away", "possession", "active")} for period in HALVES
    }
    possession, active, last_frame = 0, False, None
    with bz2.open(path, "rt") as file:
        for line in file:
            frame = json.loads(line)
            event = frame.get("game_event") or {}
            kind = event.get("game_event_type")
            active = False if kind in DEAD else True if kind in ALIVE else active
            if kind in ALIVE and event.get("home_team") is not None:
                possession = 1 if event["home_team"] else 2
            columns = frames.get(frame.get("period"))
            if columns is None:
                continue
            if frame["frameNum"] == last_frame:  # a frame with several events comes once per event: keep the last state
                columns["possession"][-1], columns["active"][-1] = possession, active
                continue
            last_frame = frame["frameNum"]
            columns["time"].append(frame["videoTimeMs"] / 1000 - kick_offs[frame["period"]])
            columns["ball"].append(ball_position(frame.get("ballsSmoothed")))
            columns["home"].append(shirt_positions(frame.get("homePlayersSmoothed")))
            columns["away"].append(shirt_positions(frame.get("awayPlayersSmoothed")))
            columns["possession"].append(possession)
            columns["active"].append(active)
    return frames


def ball_position(ball: dict | None) -> tuple[float, float]:
    """(x, y) of PFF's smoothed ball; NaN when it is not tracked."""
    if not ball or ball.get("x") is None or ball.get("y") is None:
        return np.nan, np.nan
    return float(ball["x"]), float(ball["y"])


def shirt_positions(players: list | None) -> dict[int, tuple[float, float]]:
    """{shirt number: (x, y)} of PFF's smoothed players of one side; a shirt listed twice keeps its first position."""
    positions = {}
    for player in players or []:
        shirt = int(player["jerseyNum"])
        if shirt not in positions and player.get("x") is not None and player.get("y") is not None:
            positions[shirt] = (float(player["x"]), float(player["y"]))
    return positions


def kit_frames(columns: dict[str, list], shirts: dict[tuple[str, int], str]) -> dict[str, np.ndarray]:
    """The kit's per-frame fields of one half at FRAMERATE (ball, possession, active, time, home, away, home_ids,
    away_ids) from its PFF frames (tracking_frames' columns); `shirts`: {(side, shirt number): player ID}. The players
    are those who appear in the half, in roster order."""
    source = np.array(columns["time"])
    times = np.arange(int(source[-1] * FRAMERATE) + 1) / FRAMERATE
    taken = np.searchsorted(source, times, side="right") - 1  # the last PFF frame at or before each kit frame
    missing = (taken < 0) | (times - source[np.maximum(taken, 0)] > MAX_GAP_S)
    taken = np.maximum(taken, 0)
    ball = np.array(columns["ball"], dtype=float)[taken]
    ball[missing] = np.nan
    fields = {
        "ball": ball,
        "possession": np.array(columns["possession"], dtype=np.int8)[taken],
        "active": np.array(columns["active"], dtype=bool)[taken] & ~missing,
        "time": times,
    }
    roster_order = {key: index for index, key in enumerate(shirts)}
    for side in ("home", "away"):
        seen = {shirt for frame in columns[side] for shirt in frame}
        order = sorted(seen, key=lambda shirt: (roster_order.get((side, shirt), len(roster_order)), shirt))
        column = {shirt: index for index, shirt in enumerate(order)}
        positions = np.full((len(source), len(order), 2), np.nan)
        for row, frame in enumerate(columns[side]):
            for shirt, xy in frame.items():
                positions[row, column[shirt]] = xy
        positions = positions[taken]
        positions[missing] = np.nan
        fields[side] = positions
        fields[f"{side}_ids"] = np.array([shirts.get((side, shirt), f"{side}-{shirt}") for shirt in order], dtype=str)
    return fields


def half_events(
    events: list[dict], period: int, kick_off_s: float, duration_s: float, teams: dict[str, str]
) -> dict[str, np.ndarray]:
    """The kit's EVENT_FIELDS of the events of `period` from its kick-off (video time `kick_off_s`) to `duration_s`
    later, in the file's order; `teams`: {player ID: team ID}. Every event is available when it happens."""
    rows = []
    for event in events:
        if event["gameEvents"].get("period") != period or event.get("startTime") is None:
            continue
        time = event["startTime"] - kick_off_s
        if 0 <= time <= duration_s:
            for kind, attributes in dfl_events(event, teams):
                rows.append((time, time, kind, json.dumps(attributes), f"{event['gameEventId']}-{kind}"))
    columns = list(zip(*rows)) if rows else [[]] * len(EVENT_FIELDS)
    types = (float, float, str, str, str)
    return {name: np.array(column, dtype=kind) for name, column, kind in zip(EVENT_FIELDS, columns, types)}


def dfl_events(event: dict, teams: dict[str, str]) -> list[tuple[str, dict]]:
    """(DFL type, DFL attributes) of the events a PFF event stands for: its set piece, its possession event (if of
    EVENT_TYPES) and its foul. A challenge changes possession if its winner is not of the side on the ball."""
    game_event, possession_event = event["gameEvents"], event.get("possessionEvents") or {}
    on_ball = identifier(game_event.get("teamId"))
    found = []
    set_piece = SET_PIECES.get(game_event.get("setpieceType"))
    if set_piece:
        found.append((set_piece, {"Player": identifier(game_event.get("playerId")), "Team": on_ball}))
    if possession_event.get("possessionEventType") in EVENT_TYPES:
        kind, player_field, outcome_field = EVENT_TYPES[possession_event["possessionEventType"]]
        player = identifier(possession_event.get(player_field))
        team = teams.get(player, on_ball)
        if kind == "TacklingGame":
            attributes = {"Winner": player, "WinnerTeam": team, "PossessionChange": str(team != on_ball).lower()}
        else:
            attributes = {"Player": player, "Team": team}
        outcome = possession_event.get(outcome_field) if outcome_field else None
        if outcome in COMPLETE + FAILED:
            attributes["Evaluation"] = "successfullyCompleted" if outcome in COMPLETE else "unsuccessful"
        if possession_event["possessionEventType"] == "CL":
            attributes["DefensiveClearance"] = "true"
        found.append((kind, {name: value for name, value in attributes.items() if value is not None}))
    foul = event.get("fouls") or {}
    if foul.get("foulType"):
        culprit = identifier(foul.get("finalCulpritPlayerId") or foul.get("onFieldCulpritPlayerId"))
        found.append(
            (
                "Foul",
                {name: value for name, value in {"Fouler": culprit, "TeamFouler": teams.get(culprit)}.items() if value},
            )
        )
    return found
