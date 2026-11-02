"""Passes and crosses of a half with their outcome and the point where the ball went, to test pitch-control models.

A completed pass ends where the ball first comes within REACH_M of its recipient, at most MAX_FLIGHT_S
after it was played; an unsuccessful one where it first comes within REACH_M of the first opponent to
play it (an on-ball event within MAX_FLIGHT_S, either player of a duel), at most END_TOLERANCE_S after
that event. Players already within REACH_M of the ball when it is played (a challenger, the recipient
of a pass of a metre or two) do not count, so passes blocked at the foot are left out. The DFL events'
own end points (to_x, to_y) mostly repeat the start. Event times are moved to the tracking clock by the
offset that brings the acting players closest to their events, as restore_trajectories estimates it.
"""
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from floodlight import XY, Events, Pitch, Teamsheet

from preprocessing.trajectory_restoring import _event_distances, _event_points

PASS = r"(^|_)Play_(Pass|Cross)$"  # passes and crosses, from open play and from set pieces
ON_BALL = r"(^|_)Play_|ShotAtGoal|^TacklingGame$|^OtherBallAction$|^BallClaiming$|^BallDeflection$"
OUTCOME = {"successfullyCompleted": 1, "successful": 1, "unsuccessful": 0}  # DFL Evaluation
MIN_FLIGHT_S, MAX_FLIGHT_S, END_TOLERANCE_S = 0.2, 5.0, 0.5
REACH_M = 2.0  # a player this close to the ball has reached it
MAX_OFFSET_S = 10.0  # the event clock offset is searched within ± this, as in restore_trajectories
BOX_DEPTH_M, BOX_HALF_WIDTH_M = 16.5, 20.16
COLUMNS = ["event", "side", "pID", "eID", "distance", "completed", "frame", "x0", "y0", "end_status"]
END_COLUMNS = ["x1", "y1", "end_frame", "length", "cross", "set_piece", "end_zone"]  # passes with an end point

Player = tuple[str, int]  # (side, xID)


def _shift(events: dict[str, Events], pitch: Pitch) -> NDArray[np.float64] | float:
    """What to subtract from the event coordinates to reach the tracking's: DFL events start at the
    bottom-left corner, the tracking at the centre spot."""
    bottom_left = all(ev.events[["at_x", "at_y"]].min().min() >= 0 for ev in events.values())
    return np.array([np.ptp(pitch.xlim), np.ptp(pitch.ylim)]) / 2 if bottom_left else 0.0


def event_clock_offset(
    teams: dict[str, XY],
    events: dict[str, Events],
    teamsheets: dict[str, Teamsheet],
    pitch: Pitch,
    max_offset_s: float = MAX_OFFSET_S,
) -> float:
    """Seconds to add to a half's event gameclock to reach its tracking clock: the offset (to the frame) at which
    the acting players are closest to their events (median distance), as restore_trajectories estimates it."""
    rate = teams["Home"].framerate
    steps = round(max_offset_s * rate)
    offsets = np.arange(-steps, steps + 1) / rate
    shift = _shift(events, pitch)
    distances = []
    for side in teamsheets:
        positions = teams[side].xy.reshape(len(teams[side]), -1, 2)
        points = _event_points(events[side], teamsheets[side], shift)
        distances.append(_event_distances(positions, *points, offsets, rate))
    distances = np.hstack(distances)
    if not distances.size:
        return 0.0
    return float(offsets[np.argmin(np.median(distances, axis=1))])


class _Half:
    """One half: its events on the tracking clock, and the positions showing where the ball went."""

    def __init__(
        self,
        teams: dict[str, XY],
        ballstatus: NDArray,
        events: dict[str, Events],
        teamsheets: dict[str, Teamsheet],
        pitch: Pitch,
    ):
        self.rate, self.frames = teams["Home"].framerate, len(teams["Home"])
        self.shift = _shift(events, pitch)
        offset = event_clock_offset(teams, events, teamsheets, pitch)

        # The events of both teams with a player, in time order
        table = pd.concat([events[side].events.assign(side=side) for side in teamsheets], ignore_index=True)
        table = table[table["pID"].notna()].sort_values("gameclock", kind="stable")
        self.events = table.reset_index(drop=True)
        self.kind = self.events["eID"].astype(str)
        self.clock = self.events["gameclock"].to_numpy(float)
        self.frame = np.rint((self.clock + offset) * self.rate).astype(int)
        self.on_ball = np.flatnonzero(self.kind.str.contains(ON_BALL).to_numpy())

        # The positions
        self.where = {  # pID -> (side, xID)
            pid: (side, x)
            for side, ts in teamsheets.items()
            for pid, x in ts.get_links("pID", "xID").items()
        }
        self.players = {side: teams[side].xy.reshape(self.frames, -1, 2) for side in teamsheets}
        self.ball = teams["Ball"].xy.reshape(self.frames, -1)[:, :2]
        self.alive = ballstatus == 1

    def qualifier(self, i: int) -> dict:
        value = self.events.at[i, "qualifier"]
        return value if isinstance(value, dict) else {}

    def at_ball(self, player: Player, frame: int) -> bool:
        """Whether `player` is within REACH_M of the ball in `frame` (no if either is untracked)."""
        side, x = player
        return bool(np.hypot(*(self.ball[frame] - self.players[side][frame, x])) <= REACH_M)

    def targets(self, i: int, outcome: int, side: str) -> tuple[list[Player], int, str | None]:
        """Whom pass `i` went to, the last frame to look for the ball reaching them, and why there
        is nobody: the recipient of a completed pass; for an unsuccessful one, the players of the
        first on-ball event within MAX_FLIGHT_S with an opponent who is not at the ball already."""
        start = self.frame[i]
        if outcome:
            recipient = self.qualifier(i).get("Recipient")
            if recipient not in self.where:
                return [], start, "no recipient"
            if self.at_ball(self.where[recipient], start):
                return [], start, "recipient at the ball when it was played"
            return [self.where[recipient]], start + round(MAX_FLIGHT_S * self.rate), None

        for j in self.on_ball[self.on_ball > i]:
            if self.clock[j] - self.clock[i] > MAX_FLIGHT_S:
                break
            q = self.qualifier(j)
            involved = (self.events.at[j, "pID"], q.get("Winner"), q.get("Loser"))
            opponents = [
                self.where[pid]
                for pid in involved
                if pid in self.where
                and self.where[pid][0] != side
                and not self.at_ball(self.where[pid], start)
            ]
            if opponents:
                return opponents, self.frame[j] + round(END_TOLERANCE_S * self.rate), None
        return [], start, f"no opponent played the ball within {MAX_FLIGHT_S:g} s"

    def reception(self, start: int, targets: list[Player], stop: int) -> tuple[int, str | None]:
        """The first frame from MIN_FLIGHT_S after `start` to `stop` in which the ball comes within
        REACH_M of a target, and why there is none (never reached, or the ball went dead first)."""
        first, last = start + round(MIN_FLIGHT_S * self.rate), min(stop, self.frames - 1)
        ball = self.ball[first:last + 1]
        gaps = [np.hypot(*(ball - self.players[side][first:last + 1, x]).T) for side, x in targets]
        reached = np.flatnonzero(np.fmin.reduce(gaps) <= REACH_M)  # fmin skips untracked frames
        if not len(reached):
            return -1, f"ball never within {REACH_M:g} m of the player"

        end = first + reached[0]
        alive = self.alive[first:end + 1]  # a set piece's ball may come alive only after the kick
        if not alive[-1] or (alive[:-1] & ~alive[1:]).any():
            return -1, "ball dead before it was reached"
        return end, None


def _end_zone(end: NDArray, direction: str, pitch: Pitch) -> str:
    """Where a pass ended, from the passer's view: "opponent box", "own box" or "elsewhere"."""
    from_own_goal = end[0] - pitch.xlim[0] if direction == "lr" else pitch.xlim[1] - end[0]
    if abs(end[1] - np.mean(pitch.ylim)) >= BOX_HALF_WIDTH_M:
        return "elsewhere"
    if from_own_goal > np.ptp(pitch.xlim) - BOX_DEPTH_M:
        return "opponent box"
    return "own box" if from_own_goal < BOX_DEPTH_M else "elsewhere"


def passes(
    teams: dict[str, XY],
    ballstatus: NDArray,
    events: dict[str, Events],
    teamsheets: dict[str, Teamsheet],
    pitch: Pitch,
) -> pd.DataFrame:
    """One row per pass and cross of a half with an outcome. teams: the half's "Home", "Away" and "Ball" XY (cleaned,
    playing directions set); ballstatus: 1 where the ball is alive; events: the half's "Home" and "Away" Events.

    Columns: event (index among the half's events), side and pID of the passer, eID, DFL distance
    class, completed (1 / 0), frame of the pass, x0, y0 (the ball then), end_status ("ok" or why
    there is no end point), and for "ok" the end point x1, y1, the frame the ball got there
    (end_frame), length, cross, set_piece and end_zone ("opponent box", "own box" or "elsewhere").
    """
    half = _Half(teams, ballstatus, events, teamsheets, pitch)
    rows = []
    for i in np.flatnonzero(half.kind.str.contains(PASS).to_numpy()):
        q = half.qualifier(i)
        outcome = OUTCOME.get(q.get("Evaluation"))
        start, side = half.frame[i], half.events.at[i, "side"]
        if outcome is None or not 0 <= start < half.frames:
            continue

        if np.isfinite(half.ball[start]).all():
            origin = half.ball[start]
        else:  # the event's own location
            origin = half.events.loc[i, ["at_x", "at_y"]].to_numpy(float) - half.shift
        row = {
            "event": i,
            "side": side,
            "pID": half.events.at[i, "pID"],
            "eID": half.kind[i],
            "distance": q.get("Distance"),
            "completed": outcome,
            "frame": start,
            "x0": origin[0],
            "y0": origin[1],
            "end_status": "ok",
        }
        rows.append(row)

        targets, stop, problem = half.targets(i, outcome, side)
        if problem is None:
            end_frame, problem = half.reception(start, targets, stop)
        if problem is not None:
            row["end_status"] = problem
            continue

        end = half.ball[end_frame]
        row.update(
            x1=end[0],
            y1=end[1],
            end_frame=end_frame,
            length=float(np.hypot(*(end - origin))),
            cross="Cross" in half.kind[i],
            set_piece=not half.kind[i].startswith("Play_"),
            end_zone=_end_zone(end, teams[side].direction, pitch),
        )
    return pd.DataFrame(rows, columns=COLUMNS + END_COLUMNS)
