"""Pitch control videos of a match, one video per model, from the matches' XML files with the model's preprocessing:
restored trajectories and playing directions (pipelines.match_tables.prepare_match), double-smoothed velocities.

Examples:
    python3 -m pitch_control.pitch_control_example                                  # J03WPY, 3 minutes from 6:00
    python3 -m pitch_control.pitch_control_example --time 63:20 --duration 60       # 1 minute from 63:20
    python3 -m pitch_control.pitch_control_example --time 45+1:30 --models fs kde   # first-half stoppage time
    python3 -m pitch_control.pitch_control_example --match J03WMX --goalkeepers out # another match, no goalkeepers

Run from the repository root.
"""

import argparse
import time
from pathlib import Path

from data_loading.util import DATA_FOLDER
from kinematics.kinematics import velocities
from pipelines.match_tables import MODEL, prepare_match, variant_players
from pitch_control.pitch_control_models import (
    voronoi_control,
    fernandez_bornn_control,
    fit_movement_model,
    kde_control,
    fujimura_sugihara_control,
    higgins_control,
)
from pitch_control.pitch_control_video import pitch_control_video

HALF_S = 45 * 60  # the match clock reads 45:00 at the second half's kick-off
HALVES = {1: "firstHalf", 2: "secondHalf"}
TITLES = {
    "voronoi": "Voronoi (Euclidean)",
    "manhattan": "Voronoi (Manhattan)",
    "fb": "Fernández & Bornn",
    "kde": "Kernel-density movement model",
    "fs": "Fujimura & Sugihara + Spearman",
    "higgins": "Higgins et al. (arrival times, split control)",
}


def parse_match_time(text: str) -> tuple[int, float]:
    """Match clock 'MM:SS', or '45+MM:SS' / '90+MM:SS' in stoppage time -> (period, seconds since its kick-off).
    A plain clock from 45:00 on means the second half."""
    if "+" in text:
        regular, extra = text.split("+")
        minutes, seconds = extra.split(":")
        clock = int(regular) * 60 + int(minutes) * 60 + float(seconds)
        period = 1 if int(regular) == 45 else 2
    else:
        minutes, seconds = text.split(":")
        clock = int(minutes) * 60 + float(seconds)
        period = 1 if clock < HALF_S else 2
    return period, clock - (period - 1) * HALF_S


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", default="J03WPY", help="match ID, e.g. J03WPY or DFL-MAT-J03WPY (default J03WPY)")
    parser.add_argument(
        "--data-folder",
        default=DATA_FOLDER,
        help=f"folder with the matches' XML files, downloaded if missing (default {DATA_FOLDER})",
    )
    parser.add_argument(
        "--time",
        default="6:00",
        help="match clock at the start: MM:SS, or 45+MM:SS / 90+MM:SS in stoppage time (default 6:00)",
    )
    parser.add_argument("--duration", type=float, default=180, help="video length in seconds (default 180)")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=TITLES,
        default=["voronoi", "fb", "kde", "fs"],
        help="models to render (default: voronoi fb kde fs)",
    )
    parser.add_argument(
        "--goalkeepers",
        choices=("in", "out"),
        default="in",
        help="goalkeepers in pitch control (default) or out; they are drawn either way",
    )
    parser.add_argument(
        "--grid",
        type=int,
        default=150,
        help="grid points per side for the smooth models; Voronoi uses twice as many for sharp borders (default 150)",
    )
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the videos (default: here)")
    args = parser.parse_args()
    try:
        period, seconds = parse_match_time(args.time)
    except ValueError:
        parser.error(f"--time {args.time!r}: expected MM:SS, 45+MM:SS or 90+MM:SS")

    # Data: the match as the model's tables see it
    m, positions, roster, _ = prepare_match(args.match, MODEL, args.data_folder)
    half = HALVES[period]
    home, away, ball, pitch = positions[half]["Home"], positions[half]["Away"], positions[half]["Ball"], m.pitch
    start = round(seconds * home.framerate)  # frames run without gaps from the period's kick-off
    if not 0 <= start < len(home):
        parser.error(f"--time {args.time}: period {period} lasts only {len(home) / home.framerate / 60:.1f} minutes")
    frames = range(start, min(start + round(args.duration * home.framerate), len(home)))
    home_v, away_v = velocities(home), velocities(away)  # computed once, shared by the models

    # The players who own space: everyone, or everyone but the goalkeepers (all are drawn)
    xy, vel = {"Home": home, "Away": away}, {"Home": home_v, "Away": away_v}
    if args.goalkeepers == "out":
        for side in xy:
            xy[side], keep = variant_players(xy[side], roster, side, goalkeepers=False)
            vel[side] = vel[side][:, keep]
    h, a, hv, av = xy["Home"], xy["Away"], vel["Home"], vel["Away"]
    other_halves = [positions[other][side] for other in positions if other != half for side in ("Home", "Away")]
    movement = lambda: fit_movement_model(other_halves)  # fitted on the other half: no look-ahead

    # One video per model; the masks of the next model are computed after the previous video is saved
    control = {
        "voronoi": lambda: voronoi_control(h, a, pitch, frames, grid=2 * args.grid),
        "manhattan": lambda: voronoi_control(h, a, pitch, frames, grid=2 * args.grid, p=1),
        "fb": lambda: fernandez_bornn_control(h, a, ball, pitch, frames, args.grid, hv, av),
        "kde": lambda: kde_control(h, a, pitch, frames, movement(), args.grid, hv, av),
        "fs": lambda: fujimura_sugihara_control(h, a, pitch, frames, args.grid, hv, av),
        "higgins": lambda: higgins_control(h, a, pitch, frames, args.grid, hv, av),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.goalkeepers == "in" else "_gk_out"
    for name in args.models:
        t0 = time.perf_counter()
        path = args.out / f"pitch_control_{args.match[-6:]}_{name}{suffix}_{args.time.replace(':', '-')}.mp4"
        title = TITLES[name] + ("" if args.goalkeepers == "in" else ", goalkeepers out")
        pitch_control_video(control[name](), home, away, ball, pitch, frames, path=str(path), title=title)
        print(f"{path}: {len(frames)} frames in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
