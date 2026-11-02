"""Per-match tables behind the baseline and the model analyses, cached as parquet per match.

A MatchConfig fixes how a match becomes tables: the cleaning, the smoothing of the kinematics, the roles of
the position codes and the pitch-control variants. BASELINE reproduces the published baseline; MODEL is the
model with the goalkeepers in pitch control (with_goalkeepers(MODEL, False) is the original notebook's).

per_minute: one row per player, whole match minute and half (first-half stoppage time is kept
    apart from the second half's start): kinematic frames, minutes on the pitch, load ∫|a|² dt,
    distance, mean depth from the own goal, mean score difference (own view), and per variant the
    player's mean area over the minute's snapshots, their mean share of their team's area in them, and
    their number.
snapshots: one row per variant and sampled frame: the home share of the pitch (the home players'
    areas), possession, ball position, tracked players per team and, for the arrival-time
    variants, the split control's mean, contested share, attacking thirds and ZONES.
events: goals and red cards (preprocessing.match_state.match_events), with their match minute.
qa: one row per half and side: tracked player-frames, those blanked by the cleaning, speeds.
passes: with the config's pass_test, one row per pass and cross (preprocessing.passes.passes) with
    each variant's control of its end point for the passing team (control_<variant>).
"""
import hashlib
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from floodlight import XY, Pitch

from data_loading.match import read_match
from data_loading.util import DATA_FOLDER, PathLike
from kinematics.kinematics import (
    GRADIENT_ORDER,
    GRADIENT_WINDOW,
    POSITION_WINDOW,
    SAVGOL_ORDER,
    VELOCITY_WINDOW,
    frame_distance,
    frame_load,
    gradient_kinematics,
    kinematics,
)
from pitch_control.pitch_control_models import (
    control_at,
    fernandez_bornn_areas,
    fit_movement_model,
    fujimura_sugihara_areas,
    higgins_areas,
    higgins_control,
    kde_areas,
    voronoi_areas,
)
from preprocessing.match_state import (
    PERIODS,
    depth,
    match_events,
    match_minutes,
    score_difference,
    set_playing_directions,
)
from preprocessing.passes import passes
from preprocessing.roles import BASELINE_ROLES, ROLES, players
from preprocessing.speed_jumps import remove_speed_jumps
from preprocessing.trajectory_restoring import restore_trajectories

CACHE = Path("outputs") / "cache"
CHUNK_FRAMES = 250  # snapshots per call of a pitch-control model (bounds the masks' memory)
CONTESTED = 0.1  # a cell is contested where the home control is within this of 0.5
ZONES = (4, 3)  # zones along the pitch (from the home goal) and across it, numbered across first
TABLES = ("per_minute", "snapshots", "events", "qa", "passes")
TABLES_VERSION = 3  # bump when the tables' contents change, so cached tables are recomputed
_COMPUTED = set()  # (cache key, match) computed in this process: --overwrite recomputes them once


# How a match becomes tables


@dataclass(frozen=True)
class Smoothing:
    """Savitzky-Golay smoothing of the kinematics: "double" (kinematics.kinematics: slope over
    `window` frames, then the velocity smoothed over `velocity_window`) or "gradient"
    (kinematics.gradient_kinematics: positions smoothed over `window`, then finite differences)."""

    method: str = "double"
    window: int = POSITION_WINDOW
    velocity_window: int = VELOCITY_WINDOW
    order: int = SAVGOL_ORDER

    def __call__(self, xy: XY) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.method == "double":
            return kinematics(xy, self.window, self.velocity_window, self.order)
        if self.method == "gradient":
            return gradient_kinematics(xy, self.window, self.order)
        raise ValueError(f"unknown smoothing {self.method!r}")


@dataclass(frozen=True)
class Variant:
    """One definition of pitch control.

    model: "voronoi" (Euclidean; params p), "higgins" (arrival times of Higgins et al.; params of
    higgins_control), "fb" (Fernández & Bornn), "kde" (kernel-density movement model, fitted on the match's other
    half) or "fs" (Fujimura & Sugihara); the last three give expected areas. Cells of about `cell_m` metres; a
    snapshot every `sample_s` seconds, only while the ball is in play if `in_play_only`, and only when both teams
    have `min_players` tracked players (goalkeepers are counted, and own space, only if `goalkeepers`).
    """

    model: str = "voronoi"
    goalkeepers: bool = True
    in_play_only: bool = False
    sample_s: float = 1.0
    min_players: int = 1
    cell_m: float = 1.0
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MatchConfig:
    """How a match becomes tables: cleaning ("speed_jumps" or "restore"), smoothing, roles and
    pitch-control variants; with `pass_test`, every variant's control of every pass's end point."""

    name: str
    cleaning: str
    smoothing: Smoothing
    roles: dict = field(default_factory=lambda: dict(ROLES))
    variants: dict = field(default_factory=dict)
    pass_test: bool = False

    def key(self) -> str:
        """Cache folder of the configuration: its name and a hash of its settings."""
        settings = f"{TABLES_VERSION} {self!r}".encode()
        return f"{self.name}-{hashlib.sha1(settings).hexdigest()[:8]}"


BASELINE = MatchConfig(  # the published baseline: goalkeepers in, all frames, 2 m cells every 10 s
    name="baseline",
    cleaning="speed_jumps",
    smoothing=Smoothing("gradient", GRADIENT_WINDOW, order=GRADIENT_ORDER),
    roles=dict(BASELINE_ROLES),
    variants={
        "voronoi": Variant("voronoi", goalkeepers=True, in_play_only=False, sample_s=10, min_players=8, cell_m=2.0),
    },
)
MODEL = MatchConfig(  # the model: goalkeepers in, ball in play, 1 m cells every second
    name="model",
    cleaning="restore",
    smoothing=Smoothing("double"),
    variants={
        "voronoi": Variant("voronoi", goalkeepers=True, in_play_only=True, sample_s=1),
        "higgins": Variant(
            "higgins",
            goalkeepers=True,
            in_play_only=True,
            sample_s=1,
            params=dict(vmax=7.5, reaction_s=0.3, t0_s=0.5),
        ),
    },
    pass_test=True,
)


def with_goalkeepers(config: MatchConfig, goalkeepers: bool) -> MatchConfig:
    """`config` with the goalkeepers in or out of every variant's pitch control; out, its name gets
    "_gk_out" (with_goalkeepers(MODEL, False) is the original notebook's model)."""
    variants = {name: replace(v, goalkeepers=goalkeepers) for name, v in config.variants.items()}
    name = config.name.removesuffix("_gk_out") + ("" if goalkeepers else "_gk_out")
    return replace(config, name=name, variants=variants)


# Reading and cleaning a match


def prepare_match(match: str, config: MatchConfig, data_folder: PathLike = DATA_FOLDER) -> tuple:
    """`match` read, cleaned as `config` says and with its playing directions set: (the Match, the
    cleaned positions, the roster of preprocessing.roles.players, speed jumps per half and side)."""
    match_data = read_match(match, data_folder)
    roster = players(match_data.teamsheets, config.roles)
    teamsheets, pitch = match_data.teamsheets, match_data.pitch

    if config.cleaning == "restore":
        positions = restore_trajectories(match_data.positions, match_data.events, teamsheets, pitch)
        steps = {}
    elif config.cleaning == "speed_jumps":
        positions, steps = {}, {}
        for half, teams in match_data.positions.items():
            positions[half] = dict(teams)
            for side in ("Home", "Away"):
                positions[half][side], steps[half, side] = remove_speed_jumps(teams[side])
    else:
        raise ValueError(f"unknown cleaning {config.cleaning!r}")

    set_playing_directions(positions, teamsheets, pitch)
    return match_data, positions, roster, steps


def variant_players(xy: XY, roster: pd.DataFrame, side: str, goalkeepers: bool) -> tuple[XY, NDArray[np.int64]]:
    """The team's XY with or without its goalkeepers' columns, and the xIDs it keeps."""
    roles = roster[roster["side"] == side].sort_values("xID")["role"]
    keep = np.flatnonzero((roles != "Goalkeeper").to_numpy() | goalkeepers)
    columns = xy.xy.reshape(len(xy), -1, 2)[:, keep].reshape(len(xy), -1)
    return XY(columns, framerate=xy.framerate, direction=xy.direction), keep


# The pieces of a match's tables


class _Clock(NamedTuple):
    """When the frames of a half happen: each frame's match minute and whether it is stoppage
    time, the first frame of every minute, and each minute's mean score difference (home view)."""

    minute: NDArray[np.int64]
    stoppage: NDArray[np.bool_]
    starts: NDArray[np.int64]
    score_mean: NDArray[np.float64]


def _per_minute_sums(values: NDArray, starts: NDArray[np.int64]) -> NDArray[np.float64]:
    """(minutes, players) sums of (frames, players) `values` over the minutes starting at frames
    `starts`; NaN counts as 0."""
    return np.add.reduceat(np.nan_to_num(values.astype(float)), starts, axis=0)


def _clock(half: str, frames: int, rate: float, event_table: pd.DataFrame, halves: list[str]) -> _Clock:
    """The _Clock of a half of `frames` frames, its score from the goals of `event_table`."""
    minute, stoppage = match_minutes(half, frames, rate)
    starts = np.flatnonzero(np.diff(minute, prepend=-1))  # first frame of every minute
    score = score_difference(event_table, half, halves, frames, rate)
    score_mean = _per_minute_sums(score[:, None], starts)[:, 0] / np.diff(np.r_[starts, frames])
    return _Clock(minute, stoppage, starts, score_mean)


def _player_minutes(
    xy: XY, side: str, half: str, clock: _Clock, smoothing: Smoothing, pitch: Pitch
) -> tuple[NDArray[np.float64], pd.DataFrame]:
    """The team's velocities, and one row per player and minute tracked: kinematic frames,
    minutes on the pitch, load, distance, mean depth and mean score difference (their team's view)."""
    rate, starts = xy.framerate, clock.starts
    vel, acc = smoothing(xy)
    load, dist, dep = frame_load(acc, rate), frame_distance(vel, rate), depth(xy, pitch)
    frames = _per_minute_sums(~np.isnan(load), starts)
    present = _per_minute_sums(~np.isnan(dep), starts)

    minute_i, player_i = np.nonzero(present)  # every minute a player was tracked
    at = (minute_i, player_i)
    rows = pd.DataFrame(
        {
            "half": half,
            "minute": clock.minute[starts[minute_i]],
            "stoppage": clock.stoppage[starts[minute_i]],
            "side": side,
            "xID": player_i,
            "frames": frames[at].astype(int),
            "minutes_on_pitch": frames[at] / rate / 60,
            "present": present[at].astype(int),
            "load": _per_minute_sums(load, starts)[at],
            "distance": _per_minute_sums(dist, starts)[at],
            "depth": _per_minute_sums(dep, starts)[at] / present[at],
            "score_diff": clock.score_mean[minute_i] * (1 if side == "Home" else -1),
        }
    )
    return vel, rows


def _qa_row(raw: XY, cleaned: XY, vel: NDArray, half: str, side: str, speed_jumps: int | None) -> dict:
    """A team's tracked player-frames in a half, those the cleaning blanked, and its speeds."""
    tracked = ~np.isnan(raw.xy[:, 0::2])
    speed = np.hypot(vel[..., 0], vel[..., 1])
    known = np.isfinite(speed).any()
    return {
        "half": half,
        "side": side,
        "frames": len(cleaned),
        "tracked": int(tracked.sum()),
        "blanked": int((tracked & np.isnan(cleaned.xy[:, 0::2])).sum()),
        "speed_jumps": speed_jumps,
        "speed_p50": np.nanpercentile(speed, 50) if known else np.nan,
        "speed_p99": np.nanpercentile(speed, 99) if known else np.nan,
        "speed_max": np.nanmax(speed) if known else np.nan,
    }


def _movement_models(positions: dict[str, dict[str, XY]]) -> dict[str, dict]:
    """The kernel-density movement model of each half, fitted on the match's other half (or halves),
    so that it never sees the moments it is applied to."""
    models = {}
    for half in positions:
        others = [positions[h][side] for h in positions if h != half for side in ("Home", "Away")]
        models[half] = fit_movement_model(others)
    return models


def _split_summary(control: NDArray[np.float32], direction: str) -> pd.DataFrame:
    """Per frame of (frames, ny, nx) home control: its mean, the contested share, each team's
    control of its attacking third, and the home control of the ZONES (numbered from its goal)."""
    if direction == "rl":  # home attacks towards pitch.xlim[0]: mirror so that it attacks to +x
        control = control[:, :, ::-1]
    along = np.linspace(0, 1, control.shape[2])  # 0 = the home goal line
    across = np.linspace(0, 1, control.shape[1])
    summary = {
        "split_share": control.mean(axis=(1, 2)),
        "contested": (np.abs(control - 0.5) < CONTESTED).mean(axis=(1, 2)),
        "home_att3": control[:, :, along > 2 / 3].mean(axis=(1, 2)),
        "away_att3": 1 - control[:, :, along < 1 / 3].mean(axis=(1, 2)),
    }
    zone_col = np.minimum((along * ZONES[0]).astype(int), ZONES[0] - 1)
    zone_row = np.minimum((across * ZONES[1]).astype(int), ZONES[1] - 1)
    for i in range(ZONES[0]):
        for j in range(ZONES[1]):
            zone = control[:, zone_row == j][:, :, zone_col == i]
            summary[f"zone_{i * ZONES[1] + j + 1}"] = zone.mean(axis=(1, 2))
    return pd.DataFrame(summary)


def _snapshots(
    variant: Variant,
    xy: dict[str, XY],
    vel: dict[str, NDArray],
    ball: XY,
    movement: dict | None,
    ballstatus: NDArray,
    pitch: Pitch,
) -> tuple[NDArray[np.int64], NDArray[np.float64], pd.DataFrame]:
    """A variant's sampled frames, their (frames, home + away players of `xy`) areas and its snapshot rows.
    `xy` and `vel` hold the variant's players (goalkeepers or not); `movement` is the kernel-density model."""
    home, away = xy["Home"], xy["Away"]
    velocity = dict(home_v=vel["Home"], away_v=vel["Away"])

    # The frames sampled
    frames = np.arange(0, len(home), max(round(variant.sample_s * home.framerate), 1))
    if variant.in_play_only:
        frames = frames[ballstatus[frames] == 1]
    if variant.model == "fb":  # its influence depends on where the ball is
        frames = frames[np.isfinite(ball.xy[frames, :2]).all(axis=1)]
    tracked = {side: (~np.isnan(t.xy[:, 0::2])).sum(axis=1) for side, t in xy.items()}
    enough = (tracked["Home"][frames] >= variant.min_players) & (tracked["Away"][frames] >= variant.min_players)
    frames = frames[enough]

    # The areas, in chunks of frames
    grid, params = cell_grid(pitch, variant.cell_m), variant.params
    arrival = {name: value for name, value in params.items() if name != "t0_s"}
    areas, split = [], []
    for chunk in np.array_split(frames, max(int(np.ceil(len(frames) / CHUNK_FRAMES)), 1)):
        if variant.model == "voronoi":
            chunk_areas = voronoi_areas(home, away, pitch, chunk, grid, **params)
        elif variant.model == "higgins":
            chunk_areas = higgins_areas(home, away, pitch, chunk, grid, **velocity, **arrival)
            control = higgins_control(home, away, pitch, chunk, grid, **velocity, **params)
            split.append(_split_summary(control, home.direction))
        elif variant.model == "fb":
            chunk_areas = fernandez_bornn_areas(home, away, ball, pitch, chunk, grid, **velocity)
        elif variant.model == "kde":
            chunk_areas = kde_areas(home, away, pitch, chunk, movement, grid, **velocity, **params)
        elif variant.model == "fs":
            chunk_areas = fujimura_sugihara_areas(home, away, pitch, chunk, grid, **velocity, **params)
        else:
            raise ValueError(f"unknown pitch-control model {variant.model!r}")
        areas.append(chunk_areas)
    areas = np.vstack(areas)

    rows = pd.DataFrame(
        {
            "frame": frames,
            "home_share": np.nansum(areas[:, :home.N], axis=1) / np.nansum(areas, axis=1),
            "players_home": tracked["Home"][frames],
            "players_away": tracked["Away"][frames],
        }
    )
    if split:
        rows = pd.concat([rows, pd.concat(split, ignore_index=True)], axis=1)
    return frames, areas, rows


def _minute_areas(
    areas: NDArray[np.float64], keep: dict[str, NDArray[np.int64]], minutes: NDArray, name: str
) -> pd.DataFrame:
    """Every player's mean area per minute over the snapshots they were tracked in, their mean share of
    their team's area in them and their number: area_<name>, team_share_<name>, snapshots_<name>."""
    columns = [("Home", x) for x in keep["Home"]] + [("Away", x) for x in keep["Away"]]
    home_cols = np.arange(areas.shape[1]) < len(keep["Home"])
    team_area = np.where(  # (snapshots, players): the area of each player's team
        home_cols,
        np.nansum(areas[:, home_cols], axis=1, keepdims=True),
        np.nansum(areas[:, ~home_cols], axis=1, keepdims=True),
    )
    long = pd.DataFrame(
        {
            "minute": np.repeat(minutes, len(columns)),
            "side": np.tile([side for side, _ in columns], len(minutes)),
            "xID": np.tile([x for _, x in columns], len(minutes)),
            "area": areas.ravel(),
            "share": (areas / team_area).ravel(),
        }
    )
    means = long.dropna(subset=["area"]).groupby(["minute", "side", "xID"]).agg(
        area=("area", "mean"), share=("share", "mean"), snapshots=("area", "size")
    )
    means.columns = [f"area_{name}", f"team_share_{name}", f"snapshots_{name}"]
    return means.reset_index()


def _pass_control(
    variant: Variant,
    xy: dict[str, XY],
    vel: dict[str, NDArray],
    ball: XY,
    movement: dict | None,
    table: pd.DataFrame,
) -> NDArray[np.float64]:
    """The passing team's control of the end point of every pass of `table` in its frame."""
    home = control_at(
        variant.model,
        xy["Home"],
        xy["Away"],
        table["frame"].to_numpy(),
        table[["x1", "y1"]].to_numpy(float),
        vel["Home"],
        vel["Away"],
        ball=ball,
        movement=movement,
        **variant.params,
    )
    return np.where(table["side"] == "Home", home, 1 - home)


def cell_grid(pitch: Pitch, cell_m: float) -> tuple[int, int]:
    """Cells along x and y of about `cell_m` metres that tile the pitch."""
    return int(np.ceil(np.ptp(pitch.xlim) / cell_m)), int(np.ceil(np.ptp(pitch.ylim) / cell_m))


# A match's tables


def match_tables(match: str, config: MatchConfig, data_folder: PathLike = DATA_FOLDER) -> dict[str, pd.DataFrame]:
    """The tables of one match (see the module docstring)."""
    match_data, positions, roster, steps = prepare_match(match, config, data_folder)
    pitch = match_data.pitch
    event_table = match_events(match_data.events)
    halves = list(positions)
    uses_kde = any(variant.model == "kde" for variant in config.variants.values())
    movement = _movement_models(positions) if uses_kde else {}

    minute_rows, snapshot_rows, qa_rows, pass_rows = [], [], [], []
    for half, teams in positions.items():
        ball, ballstatus = teams["Ball"], match_data.ballstatus[half].code
        clock = _clock(half, len(teams["Home"]), teams["Home"].framerate, event_table, halves)

        # Kinematics, depth and score per player and minute
        vel, half_rows = {}, []
        for side in ("Home", "Away"):
            xy, raw = teams[side], match_data.positions[half][side]
            vel[side], rows = _player_minutes(xy, side, half, clock, config.smoothing, pitch)
            half_rows.append(rows)
            qa_rows.append(_qa_row(raw, xy, vel[side], half, side, steps.get((half, side))))
        half_rows = pd.concat(half_rows, ignore_index=True)

        # The passes, if the variants are tested on them
        half_passes = None
        if config.pass_test:
            events, teamsheets = match_data.events[half], match_data.teamsheets
            half_passes = passes(teams, ballstatus, events, teamsheets, pitch)
            half_passes.insert(0, "half", half)
            ended = (half_passes["end_status"] == "ok").to_numpy()

        # Every variant: its snapshots, the players' mean areas per minute, the passes' end points
        for name, variant in config.variants.items():
            xy, keep, goalkeepers = {}, {}, variant.goalkeepers
            for side in ("Home", "Away"):
                xy[side], keep[side] = variant_players(teams[side], roster, side, goalkeepers)
            v = {side: vel[side][:, keep[side]] for side in xy}
            kde_model = movement.get(half)
            frames, areas, rows = _snapshots(variant, xy, v, ball, kde_model, ballstatus, pitch)

            rows.insert(0, "variant", name)
            rows.insert(0, "half", half)
            rows["minute"], rows["stoppage"] = clock.minute[frames], clock.stoppage[frames]
            possession = pd.Series(match_data.possession[half].code[frames])
            rows["possession"] = possession.map({1: "Home", 2: "Away"}).to_numpy()
            rows["ball_x"], rows["ball_y"] = ball.xy[frames, 0], ball.xy[frames, 1]
            snapshot_rows.append(rows)

            minute_areas = _minute_areas(areas, keep, clock.minute[frames], name)
            half_rows = half_rows.merge(minute_areas, on=["minute", "side", "xID"], how="left")

            if half_passes is not None:
                control = np.full(len(half_passes), np.nan)
                if ended.any():
                    ended_passes = half_passes[ended]
                    control[ended] = _pass_control(variant, xy, v, ball, kde_model, ended_passes)
                half_passes[f"control_{name}"] = control

        minute_rows.append(half_rows)
        if half_passes is not None:
            pass_rows.append(half_passes)

    # The match's tables
    per_minute = pd.concat(minute_rows, ignore_index=True)
    per_minute = per_minute.merge(roster, on=["side", "xID"], how="left")
    per_minute["pitch_area"] = np.ptp(pitch.xlim) * np.ptp(pitch.ylim)
    for name in config.variants:
        per_minute[f"snapshots_{name}"] = per_minute[f"snapshots_{name}"].fillna(0).astype(int)
    event_table["minute"] = [
        PERIODS[event_half][0] + seconds / 60
        for event_half, seconds in zip(event_table["half"], event_table["gameclock"])
    ]
    teams = roster.groupby("side")["team"].first().reset_index()
    tables = {
        "per_minute": per_minute,
        "snapshots": pd.concat(snapshot_rows, ignore_index=True),
        "events": event_table,
        "qa": pd.DataFrame(qa_rows).merge(teams, on="side"),
        "passes": pd.concat(pass_rows, ignore_index=True) if pass_rows else pd.DataFrame(),
    }
    for table in tables.values():
        table.insert(0, "match", match)
    return tables


def sanity_report(tables: dict[str, pd.DataFrame]) -> str:
    """A few lines per match to check before the analysis: teams, players per half, player-frames the cleaning blanked,
    snapshots per variant (in play: one per second of play), speeds, load per minute by role, goals and red cards."""
    lines = []
    for match, qa in tables["qa"].groupby("match", sort=False):
        per_minute = tables["per_minute"][tables["per_minute"]["match"] == match]
        events = tables["events"][tables["events"]["match"] == match]
        snapshots = tables["snapshots"][tables["snapshots"]["match"] == match]
        teams = qa.groupby("side")["team"].first()
        by_role = per_minute.groupby("role")[["load", "minutes_on_pitch"]].sum()
        load_per_minute = (by_role["load"] / by_role["minutes_on_pitch"]).round(0).to_dict()
        goals = events[events["type"] == "goal"]["side"].value_counts()
        speeds = f"{qa['speed_p50'].median():.1f} / {qa['speed_p99'].median():.1f} / {qa['speed_max'].max():.1f}"
        lines += [
            f"===== {match} | {teams.get('Home')} vs {teams.get('Away')}",
            f"players tracked per half: {per_minute.groupby('half')['pID'].nunique().to_dict()}",
            f"player-frames blanked by cleaning: {qa['blanked'].sum()} of {qa['tracked'].sum()}",
            f"snapshots per variant: {snapshots['variant'].value_counts().to_dict()}",
            f"speed p50 / p99 / max (m/s): {speeds}",
            f"load per minute by role: {load_per_minute}",
            f"goals {goals.get('Home', 0)}:{goals.get('Away', 0)}, red cards {(events['type'] == 'red_card').sum()}",
        ]
    return "\n".join(lines)


def load_tables(
    matches: list[str],
    config: MatchConfig,
    data_folder: PathLike = DATA_FOLDER,
    cache: PathLike = CACHE,
    overwrite: bool = False,
) -> dict[str, pd.DataFrame]:
    """The tables of all `matches` concatenated: read from cache/<config key>/, computed and cached where missing
    or if `overwrite` (once per process, so pipelines run one after another share what the first recomputed)."""
    folder = Path(cache) / config.key()
    folder.mkdir(parents=True, exist_ok=True)
    out = {table: [] for table in TABLES}
    for match in matches:
        paths = {table: folder / f"{match}_{table}.parquet" for table in TABLES}
        stale = overwrite and (config.key(), match) not in _COMPUTED
        if stale or not all(path.exists() for path in paths.values()):
            started = time.perf_counter()
            tables = match_tables(match, config, data_folder)
            _COMPUTED.add((config.key(), match))
            for table, path in paths.items():
                tables[table].to_parquet(path, index=False)
            print(
                f"{config.name} {match}: {len(tables['per_minute'])} player-minutes, "
                f"{len(tables['snapshots'])} snapshots in {time.perf_counter() - started:.0f} s",
                flush=True,
            )
        for table, path in paths.items():
            out[table].append(pd.read_parquet(path))
    return {table: pd.concat(frames, ignore_index=True) for table, frames in out.items()}
