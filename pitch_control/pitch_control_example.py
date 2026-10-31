"""Pitch control videos of the DFL match J03WPY (Sportec open data, loaded with kloppy), one video per model.

Examples:
    python3 -m pitch_control.pitch_control_example                                  # 3 minutes from 6:00
    python3 -m pitch_control.pitch_control_example --time 63:20 --duration 60       # 1 minute from 63:20
    python3 -m pitch_control.pitch_control_example --time 45+1:30 --models fs kde   # first-half stoppage time

Run from the repository root.
"""
import argparse
import time
from pathlib import Path

from kloppy import sportec
from floodlight import XY, Pitch

from kinematics.kinematics import velocities
from pitch_control.pitch_control_models import (
    voronoi_control,
    fernandez_bornn_control,
    fit_movement_model,
    kde_control,
    fujimura_sugihara_control
)
from pitch_control.pitch_control_video import pitch_control_video

HALF_S = 45 * 60 # the match clock reads 45:00 at the second half's kick-off
TITLES = {"voronoi": "Voronoi (Euclidean)", "manhattan": "Voronoi (Manhattan)", "fb": "Fernández & Bornn",
          "kde": "Kernel-density movement model", "fs": "Fujimura & Sugihara + Spearman"}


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


def to_floodlight(tracking) -> tuple[dict[int, dict[str, XY]], Pitch]:
    """kloppy tracking data in Sportec coordinates (metres, origin at the centre spot) -> floodlight XY objects per
    period, {period: {"Home": XY, "Away": XY, "Ball": XY}} with one x, y column pair per player, and the Pitch."""
    df = tracking.to_df()
    rate = tracking.metadata.frame_rate
    data = {}
    for period, frames in df.groupby("period_id"):
        data[period] = {"Ball": XY(frames[["ball_x", "ball_y"]].to_numpy(float), framerate=rate)}
        for name, team in zip(("Home", "Away"), tracking.metadata.teams): # kloppy lists the home team first
            columns = [f"{p.player_id}_{axis}" for p in team.players if f"{p.player_id}_x" in df for axis in "xy"]
            data[period][name] = XY(frames[columns].to_numpy(float), framerate=rate)
    dims = tracking.metadata.pitch_dimensions
    pitch = Pitch(xlim=(dims.x_dim.min, dims.x_dim.max), ylim=(dims.y_dim.min, dims.y_dim.max), unit="m",
                  boundaries="flexible", length=dims.pitch_length, width=dims.pitch_width, sport="football")
    return data, pitch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--time", default="6:00", help="match clock at the start: MM:SS, or 45+MM:SS / 90+MM:SS in "
                                                      "stoppage time (default 6:00)")
    parser.add_argument("--duration", type=float, default=180, help="video length in seconds (default 180)")
    parser.add_argument("--models", nargs="+", choices=TITLES, default=["voronoi", "fb", "kde", "fs"],
                        help="models to render (default: voronoi fb kde fs)")
    parser.add_argument("--grid", type=int, default=150, help="grid points per side for the smooth models; Voronoi "
                                                              "uses twice as many for sharp borders (default 150)")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the videos (default: here)")
    args = parser.parse_args()
    try:
        period, seconds = parse_match_time(args.time)
    except ValueError:
        parser.error(f"--time {args.time!r}: expected MM:SS, 45+MM:SS or 90+MM:SS")

    # Data: kloppy's open data in metres, converted to floodlight (kloppy's frame objects are freed right after)
    data, pitch = to_floodlight(sportec.load_open_tracking_data(match_id="J03WPY", coordinates="sportec"))
    home, away, ball = data[period]["Home"], data[period]["Away"], data[period]["Ball"]
    start = round(seconds * home.framerate) # frames run without gaps from the period's kick-off
    if not 0 <= start < len(home):
        parser.error(f"--time {args.time}: period {period} lasts only {len(home) / home.framerate / 60:.1f} minutes")
    frames = range(start, min(start + round(args.duration * home.framerate), len(home)))
    home_v, away_v = velocities(home), velocities(away) # computed once, shared by the models

    # One video per model; the masks of the next model are computed after the previous video is saved
    control = {
        "voronoi": lambda: voronoi_control(home, away, pitch, frames, grid=2 * args.grid),
        "manhattan": lambda: voronoi_control(home, away, pitch, frames, grid=2 * args.grid, p=1),
        "fb": lambda: fernandez_bornn_control(home, away, ball, pitch, frames, args.grid, home_v, away_v),
        "kde": lambda: kde_control(home, away, pitch, frames, fit_movement_model(
            [data[p][team] for p in data for team in ("Home", "Away")]), args.grid, home_v, away_v),
        "fs": lambda: fujimura_sugihara_control(home, away, pitch, frames, args.grid, home_v, away_v),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        t0 = time.perf_counter()
        path = args.out / f"pitch_control_{name}_{args.time.replace(':', '-')}.mp4"
        pitch_control_video(control[name](), home, away, ball, pitch, frames, path=str(path), title=TITLES[name])
        print(f"{path}: {len(frames)} frames in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
