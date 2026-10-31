"""Per-match tables shared by the baseline and the model analyses, cached as parquet per match.

per_minute: one row per player per whole match minute (and half, so first-half stoppage time is not confused with
    the start of the second half): kinematic frames, minutes on the pitch, load ∫|a|² dt, distance, mean depth from
    the own goal, mean score difference (own team's view), and per pitch-control variant the player's mean area and
    the number of snapshots behind it.
snapshots: one row per variant and sampled frame: home share of the pitch (the home players' areas), possession,
    ball position, players per team and, for the Fujimura & Sugihara variants, the soft control of the model:
    mean home control, contested share, each team's control of its attacking third and of pitch zones.
goals: one row per goal (half, gameclock, side, minute).

Example (from the repository root):
    python3 -m pipelines.match_tables --data-folder data_matches --cache outputs/cache
"""
import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from floodlight import XY, Pitch

from data_loading.match import read_match
from data_loading.util import DATA_FOLDER, PathLike, match_ids
from kinematics.kinematics import frame_distance, frame_load, kinematics
from pitch_control.pitch_control_models import fujimura_sugihara_areas, fujimura_sugihara_control, voronoi_areas
from preprocessing.match_state import (PERIODS, depth, goals, match_minutes, score_difference,
                                       set_playing_directions)
from preprocessing.roles import players
from preprocessing.trajectory_restoring import restore_trajectories

CACHE = Path("outputs") / "cache"
CHUNK_FRAMES = 250 # snapshots evaluated per call of a pitch-control model (bounds the memory of the masks)
CONTESTED = 0.1 # a cell is contested where the home control is within this of 0.5
ZONES = (4, 3) # zones along x (from the own goal) and across the pitch, numbered 1.. along x first
TABLES = ("per_minute", "snapshots", "goals")


@dataclass(frozen=True)
class Variant:
    """One definition of pitch control. model: "voronoi" (Euclidean) or "fs" (Fujimura & Sugihara arrival times);
    snapshots every `sample_s` seconds, only while the ball is in play if `in_play_only`, and only if both teams have
    at least `min_players` tracked players (goalkeepers counted only if `goalkeepers`). `params` go to the model."""
    model: str = "voronoi"
    goalkeepers: bool = True
    in_play_only: bool = False
    sample_s: float = 1.0
    min_players: int = 1
    grid: int = 150
    params: dict = field(default_factory=dict, hash=False)


VARIANTS = {
    "baseline": Variant("voronoi", goalkeepers=True, in_play_only=False, sample_s=10, min_players=8), # Madi's
    "voronoi": Variant("voronoi", goalkeepers=False, in_play_only=True, sample_s=1), # Dimitri's Model 0
    "fs": Variant("fs", goalkeepers=False, in_play_only=True, sample_s=1), # arrival times, as Dimitri's Models 1, 1b
}


def _per_minute_sums(values: NDArray[np.float64], starts: NDArray[np.int64]) -> NDArray[np.float64]:
    """(minutes, players) sums of (frames, players) `values` over the minutes starting at frames `starts`; NaN
    counts as 0."""
    return np.add.reduceat(np.nan_to_num(values), starts, axis=0)


def _soft_summary(control: NDArray[np.float32], direction: str, pitch: Pitch) -> pd.DataFrame:
    """Per frame of (frames, grid, grid) home control: mean, contested share, home control of its attacking third,
    away control of its attacking third and home control of the ZONES (numbered from the home goal)."""
    if direction == "rl": # home attacks towards pitch.xlim[0]: mirror so that it attacks towards +x
        control = control[:, :, ::-1]
    grid = control.shape[-1]
    x = np.linspace(0, 1, grid) # along the pitch, 0 = home goal line
    y = np.linspace(0, 1, grid)
    out = {"share_soft": control.mean(axis=(1, 2)),
           "contested": (np.abs(control - 0.5) < CONTESTED).mean(axis=(1, 2)),
           "home_att3": control[:, :, x > 2 / 3].mean(axis=(1, 2)),
           "away_att3": 1 - control[:, :, x < 1 / 3].mean(axis=(1, 2))}
    col = np.minimum((x * ZONES[0]).astype(int), ZONES[0] - 1)
    row = np.minimum((y * ZONES[1]).astype(int), ZONES[1] - 1)
    for i in range(ZONES[0]):
        for j in range(ZONES[1]):
            out[f"zone_{i * ZONES[1] + j + 1}"] = control[:, row == j][:, :, col == i].mean(axis=(1, 2))
    return pd.DataFrame(out)


def _variant_snapshots(name: str, variant: Variant, home: XY, away: XY, home_v: NDArray, away_v: NDArray,
                       keep: dict[str, NDArray[np.int64]], ballstatus: NDArray, pitch: Pitch,
                       direction: str) -> tuple[NDArray[np.int64], NDArray[np.float64], pd.DataFrame]:
    """Sampled frames, (frames, kept home + kept away players) areas and the snapshot rows of one variant."""
    rate = home.framerate
    frames = np.arange(0, len(home), max(round(variant.sample_s * rate), 1))
    if variant.in_play_only:
        frames = frames[ballstatus[frames] == 1]
    xy = {side: XY(t.xy.reshape(len(t), -1, 2)[:, keep[side]].reshape(len(t), -1), framerate=rate)
          for side, t in (("Home", home), ("Away", away))}
    tracked = {side: (~np.isnan(t.xy[frames, 0::2])).sum(axis=1) for side, t in xy.items()}
    frames = frames[(tracked["Home"] >= variant.min_players) & (tracked["Away"] >= variant.min_players)]
    vel = {"Home": home_v[:, keep["Home"]], "Away": away_v[:, keep["Away"]]}

    areas, soft = [], []
    for chunk in np.array_split(frames, max(int(np.ceil(len(frames) / CHUNK_FRAMES)), 1)):
        if variant.model == "voronoi":
            areas.append(voronoi_areas(xy["Home"], xy["Away"], pitch, chunk, variant.grid, **variant.params))
        elif variant.model == "fs":
            sigma = {k: v for k, v in variant.params.items() if k == "sigma_s"}
            motion = {k: v for k, v in variant.params.items() if k != "sigma_s"}
            areas.append(fujimura_sugihara_areas(xy["Home"], xy["Away"], pitch, chunk, variant.grid, vel["Home"],
                                                 vel["Away"], **motion))
            control = fujimura_sugihara_control(xy["Home"], xy["Away"], pitch, chunk, variant.grid, vel["Home"],
                                                vel["Away"], **motion, **sigma)
            soft.append(_soft_summary(control, direction, pitch))
        else:
            raise ValueError(f"variant {name}: unknown model {variant.model!r}")
    areas = np.vstack(areas) if areas else np.empty((0, len(keep["Home"]) + len(keep["Away"])))
    rows = pd.DataFrame({"variant": name, "frame": frames,
                         "home_share": np.nansum(areas[:, :len(keep["Home"])], axis=1) / np.nansum(areas, axis=1),
                         "players_home": (~np.isnan(xy["Home"].xy[frames, 0::2])).sum(axis=1),
                         "players_away": (~np.isnan(xy["Away"].xy[frames, 0::2])).sum(axis=1)})
    if soft:
        rows = pd.concat([rows, pd.concat(soft, ignore_index=True)], axis=1)
    return frames, areas, rows


def match_tables(match: str, data_folder: PathLike = DATA_FOLDER,
                 variants: dict[str, Variant] | None = None) -> dict[str, pd.DataFrame]:
    """The per_minute, snapshots and goals tables of one match (see the module docstring)."""
    variants = VARIANTS if variants is None else variants
    m = read_match(match, data_folder)
    positions = restore_trajectories(m.positions, m.events, m.teamsheets, m.pitch)
    set_playing_directions(positions, m.teamsheets, m.pitch)
    roster = players(m.teamsheets)
    goal_table = goals(m.events)
    halves = list(positions)
    pitch_area = np.ptp(m.pitch.xlim) * np.ptp(m.pitch.ylim)

    minute_rows, snapshot_rows = [], []
    for half, teams in positions.items():
        home, away = teams["Home"], teams["Away"]
        rate, n = home.framerate, len(home)
        minute, stoppage = match_minutes(half, n, rate)
        starts = np.flatnonzero(np.diff(minute, prepend=-1)) # first frame of every minute
        score = score_difference(goal_table, half, halves, n, rate)
        score_mean = _per_minute_sums(score[:, None].astype(float), starts)[:, 0] / np.diff(np.r_[starts, n])

        # Kinematics, depth and score per player and minute
        vel, half_rows = {}, []
        for side, xy in (("Home", home), ("Away", away)):
            v, a = kinematics(xy)
            vel[side] = v
            load, dist, dep = frame_load(a, rate), frame_distance(v, rate), depth(xy, m.pitch)
            frames, present = _per_minute_sums(~np.isnan(load), starts), _per_minute_sums(~np.isnan(dep), starts)
            k, c = np.nonzero(present) # minute index, player column (xID) of every minute a player was on the pitch
            half_rows.append(pd.DataFrame({
                "half": half, "minute": minute[starts[k]], "stoppage": stoppage[starts[k]], "side": side, "xID": c,
                "frames": frames[k, c], "minutes_on_pitch": frames[k, c] / rate / 60, "present": present[k, c],
                "load": _per_minute_sums(load, starts)[k, c], "distance": _per_minute_sums(dist, starts)[k, c],
                "depth": _per_minute_sums(dep, starts)[k, c] / present[k, c],
                "score_diff": score_mean[k] * (1 if side == "Home" else -1)}))
        half_rows = pd.concat(half_rows, ignore_index=True)

        # Pitch-control snapshots, and every player's mean area per minute over the snapshots he was on the pitch
        ballstatus = m.ballstatus[half].code
        for name, variant in variants.items():
            keep = {side: np.flatnonzero((roster[roster["side"] == side].sort_values("xID")["role"]
                                          != "Goalkeeper").to_numpy() | variant.goalkeepers)
                    for side in ("Home", "Away")}
            frames, areas, rows = _variant_snapshots(name, variant, home, away, vel["Home"], vel["Away"], keep,
                                                     ballstatus, m.pitch, home.direction)
            rows.insert(0, "half", half)
            rows["minute"], rows["stoppage"] = minute[frames], stoppage[frames]
            rows["possession"] = pd.Series(m.possession[half].code[frames]).map({1: "Home", 2: "Away"}).to_numpy()
            rows["ball_x"], rows["ball_y"] = teams["Ball"].xy[frames, 0], teams["Ball"].xy[frames, 1]
            snapshot_rows.append(rows)

            columns = [("Home", x) for x in keep["Home"]] + [("Away", x) for x in keep["Away"]]
            long = pd.DataFrame({"minute": np.repeat(minute[frames], len(columns)),
                                 "side": np.tile([side for side, _ in columns], len(frames)),
                                 "xID": np.tile([x for _, x in columns], len(frames)),
                                 "area": areas.ravel()}).dropna(subset=["area"])
            mean_area = long.groupby(["minute", "side", "xID"])["area"].agg(["mean", "size"])
            mean_area.columns = [f"area_{name}", f"snapshots_{name}"]
            half_rows = half_rows.merge(mean_area.reset_index(), on=["minute", "side", "xID"], how="left")
        minute_rows.append(half_rows)

    per_minute = pd.concat(minute_rows, ignore_index=True)
    per_minute = per_minute.merge(roster, on=["side", "xID"], how="left")
    per_minute["pitch_area"] = pitch_area
    for name in variants:
        per_minute[f"snapshots_{name}"] = per_minute[f"snapshots_{name}"].fillna(0).astype(int)
    per_minute.insert(0, "match", match)
    snapshots = pd.concat(snapshot_rows, ignore_index=True)
    snapshots.insert(0, "match", match)
    goal_table.insert(0, "match", match)
    goal_table["minute"] = [PERIODS[h][0] + c / 60 for h, c in zip(goal_table["half"], goal_table["gameclock"])]
    return {"per_minute": per_minute, "snapshots": snapshots, "goals": goal_table}


def load_tables(matches: list[str], data_folder: PathLike = DATA_FOLDER, cache: PathLike = CACHE,
                variants: dict[str, Variant] | None = None, overwrite: bool = False) -> dict[str, pd.DataFrame]:
    """The tables of all `matches`, concatenated: read from `cache`, computed (and cached) where missing or if
    `overwrite`. Changing `variants` needs `overwrite`."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out = {table: [] for table in TABLES}
    for match in matches:
        paths = {table: cache / f"{match}_{table}.parquet" for table in TABLES}
        if overwrite or not all(p.exists() for p in paths.values()):
            t0 = time.perf_counter()
            tables = match_tables(match, data_folder, variants)
            for table, path in paths.items():
                tables[table].to_parquet(path, index=False)
            print(f"{match}: {len(tables['per_minute'])} player-minutes, {len(tables['snapshots'])} snapshots in "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
        for table, path in paths.items():
            out[table].append(pd.read_parquet(path))
    return {table: pd.concat(frames, ignore_index=True) for table, frames in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-folder", default=DATA_FOLDER, help=f"folder with the XML files (default {DATA_FOLDER})")
    parser.add_argument("--cache", type=Path, default=CACHE, help=f"folder for the tables (default {CACHE})")
    parser.add_argument("--matches", nargs="+", help="match IDs (default: every match in the data folder)")
    parser.add_argument("--overwrite", action="store_true", help="recompute cached tables")
    args = parser.parse_args()
    matches = args.matches or match_ids(args.data_folder)
    load_tables(matches, args.data_folder, args.cache, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
