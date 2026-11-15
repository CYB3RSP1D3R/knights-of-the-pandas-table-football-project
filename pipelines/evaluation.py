"""The pitch-control models evaluated against the baseline, goalkeepers in and out of pitch control.

1. Ladder: from the baseline to the model one choice at a time (ball in play only, snapshots with
   any number of players, 1 m cells, a snapshot a second, restored trajectories, double smoothing,
   arrival times, goalkeepers out), and back from the model one choice at a time.
2. Every model (Voronoi, Fernández & Bornn, kernel density, Fujimura & Sugihara, arrival times),
   goalkeepers in and out, on the model's data: restored trajectories, double-smoothed velocities,
   ball in play; a snapshot a second, every SAMPLE_S seconds for the slower probabilistic models.
3. Pass test: how well a model's control of the point where a pass ended, in the frame it was
   played, tells completed passes from unsuccessful ones (AUC, Brier score, log-loss,
   calibration), next to the completion rate and pass length alone.
4. One frame under every model, with the cells whose owner differs from the baseline's.

Steps 1 and 2 fit the comparison's model (share ~ load + role + match + window) on its
player-windows: the baseline's windows and roles, 15 minutes on the pitch, outfield players. The
final report has one row per model and goalkeeper setting.

Example (from the repository root):
    python3 -m pipelines.evaluation
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis import plots
from analysis.regression import ols
from analysis.windows import BASELINE_STOPPAGE, player_windows, team_shares, team_windows
from pipelines.baseline import MIN_MINUTES, WINDOW_MIN
from pipelines.common import add_common_arguments, matches, save
from pipelines.comparison import KEYS, OUTFIELD, baseline_windows, variant_row
from pipelines.match_tables import (
    BASELINE,
    MODEL,
    Variant,
    cell_grid,
    load_tables,
    prepare_match,
    variant_players,
    with_goalkeepers,
)
from pipelines.model import STOPPAGE, TEAM_WINDOW_MIN
from pitch_control.pitch_control_models import (
    fernandez_bornn_areas,
    fernandez_bornn_control,
    fit_movement_model,
    fujimura_sugihara_areas,
    fujimura_sugihara_control,
    higgins_areas,
    higgins_control,
    kde_areas,
    kde_control,
    voronoi_areas,
    voronoi_control,
)
from preprocessing.match_state import PERIODS

OUT = Path("outputs") / "evaluation"
SAMPLE_S = 5  # snapshots of the probabilistic models (kernel density: about 0.1 s a frame)
EPS = 0.01  # probabilities clipped to [EPS, 1 - EPS] for the log-loss (Voronoi's are 0, 0.5, 1)
COMPLETION_RATE = "completion rate alone"  # the pass test's benchmark that knows nothing of a pass
CONTROL_BINS = np.linspace(0, 1, 11)  # bins of control for calibration
FIGURE_GRID = 120  # grid points per side of the one-frame figure
TIMED_FRAMES = 20  # frames timed per model, on the 1 m cells of the tables

# The configurations of the per-match tables, besides BASELINE and MODEL

GK_OUT = with_goalkeepers(MODEL, False)  # the original notebook's model
PROBABILISTIC = replace(  # Fernández & Bornn, kernel density, Fujimura & Sugihara
    MODEL,
    name="models",
    variants={
        f"{model}{suffix}": Variant(model, goalkeepers=gk, in_play_only=True, sample_s=SAMPLE_S)
        for model in ("fb", "kde", "fs")
        for gk, suffix in ((True, ""), (False, "_gk_out"))
    },
)

_BASE, _ARRIVAL = BASELINE.variants["voronoi"], MODEL.variants["higgins"]
_IN_PLAY = replace(_BASE, in_play_only=True)
_ANY_PLAYERS = replace(_IN_PLAY, min_players=1)
_CELLS_1M = replace(_ANY_PLAYERS, cell_m=1.0)
_EVERY_SECOND = replace(_CELLS_1M, sample_s=1)  # = MODEL's Voronoi
LADDER_BASELINE = replace(
    BASELINE,
    name="ladder_baseline",
    variants={"in_play": _IN_PLAY, "any_players": _ANY_PLAYERS, "cells_1m": _CELLS_1M, "every_second": _EVERY_SECOND},
)
LADDER_RESTORED = replace(  # restored trajectories, the baseline's smoothing
    BASELINE,
    name="ladder_restored",
    cleaning="restore",
    variants={"voronoi": _EVERY_SECOND, "higgins": _ARRIVAL},
)
LADDER_SPEED_JUMPS = replace(  # the baseline's cleaning, double smoothing
    MODEL,
    name="ladder_speed_jumps",
    cleaning="speed_jumps",
    pass_test=False,
    variants={"higgins": _ARRIVAL},
)
LADDER_MODEL = replace(
    MODEL,
    name="ladder_model",
    pass_test=False,
    variants={
        "every_10s": replace(_ARRIVAL, sample_s=10),
        "cells_2m": replace(_ARRIVAL, cell_m=2.0),
        "eight_players": replace(_ARRIVAL, min_players=8),
        "all_frames": replace(_ARRIVAL, in_play_only=False),
    },
)
CONFIGS = [BASELINE, MODEL, GK_OUT, PROBABILISTIC, LADDER_BASELINE, LADDER_RESTORED, LADDER_SPEED_JUMPS, LADDER_MODEL]

# What the evaluation compares

LADDER = {  # direction -> steps: (label, configuration, variant)
    "from the baseline to the model": [
        ("the baseline", BASELINE, "voronoi"),
        ("+ ball in play only", LADDER_BASELINE, "in_play"),
        ("+ snapshots with any number of players", LADDER_BASELINE, "any_players"),
        ("+ 1 m cells", LADDER_BASELINE, "cells_1m"),
        ("+ a snapshot every second", LADDER_BASELINE, "every_second"),
        ("+ restored trajectories", LADDER_RESTORED, "voronoi"),
        ("+ double smoothing", MODEL, "voronoi"),
        ("+ arrival times = the model", MODEL, "higgins"),
        ("+ goalkeepers out = the original notebook", GK_OUT, "higgins"),
    ],
    "from the model back, one choice at a time": [
        ("the model", MODEL, "higgins"),
        ("Voronoi instead of arrival times", MODEL, "voronoi"),
        ("the baseline's smoothing", LADDER_RESTORED, "higgins"),
        ("the baseline's cleaning (speed jumps)", LADDER_SPEED_JUMPS, "higgins"),
        ("a snapshot every 10 s", LADDER_MODEL, "every_10s"),
        ("2 m cells", LADDER_MODEL, "cells_2m"),
        ("snapshots with 8 players a team", LADDER_MODEL, "eight_players"),
        ("all frames", LADDER_MODEL, "all_frames"),
        ("goalkeepers out (the original notebook)", GK_OUT, "higgins"),
    ],
}
MODEL_NAMES = {
    "voronoi": "Voronoi",
    "fb": "Fernández & Bornn",
    "kde": "kernel density",
    "fs": "Fujimura & Sugihara",
    "higgins": "arrival times (Higgins)",
}


SOURCES = {  # (model, goalkeepers) -> (configuration, variant) of its tables
    ("voronoi", "in"): (MODEL, "voronoi"),
    ("voronoi", "out"): (GK_OUT, "voronoi"),
    ("fb", "in"): (PROBABILISTIC, "fb"),
    ("fb", "out"): (PROBABILISTIC, "fb_gk_out"),
    ("kde", "in"): (PROBABILISTIC, "kde"),
    ("kde", "out"): (PROBABILISTIC, "kde_gk_out"),
    ("fs", "in"): (PROBABILISTIC, "fs"),
    ("fs", "out"): (PROBABILISTIC, "fs_gk_out"),
    ("higgins", "in"): (MODEL, "higgins"),
    ("higgins", "out"): (GK_OUT, "higgins"),
}

# The report's column names (the code's names on the left; names not listed stay as they are)

LABELS = {
    "snapshot_s": "snapshot every (s)",
    "mean_share": "mean share %",
    "coef": "coef (pp per +10 load)",
    "coef_pct": "coef % of mean share",
    "coef_pct_se": "se % of mean share",
    "r2": "R²",
    "gain_pct": "LOMO gain from load %",
    "defender_slope": "defender slope",
    "defender_t": "defender t",
    "corr_baseline": "corr with baseline share",
    "team_corr": "team share corr with baseline",
    "team_mad": "team share mean |difference| (pp)",
    "team_depth_coef": "team: depth coef (pp per m)",
    "team_depth_t": "team: depth t",
    "team_load_coef": "team: load coef (pp per unit)",
    "team_load_t": "team: load t",
    "team_r2": "team: R²",
    "team_n": "team: n",
    "completed_pct": "completed %",
    "auc": "AUC",
    "brier": "Brier",
    "log_loss": "log-loss",
    "brier_recalibrated": "Brier, recalibrated",
    "pass_auc": "pass AUC",
    "pass_brier": "pass Brier",
    "pass_auc_box": "pass AUC, into the box",
    "ms_per_frame": "ms per frame",
}
REPORT_COLUMNS = [
    "model",
    "goalkeepers",
    "snapshot_s",
    "corr_baseline",
    "coef_pct",
    "t",
    "r2",
    "gain_pct",
    "defender_slope",
    "defender_t",
    "team_corr",
    "team_depth_t",
    "team_load_t",
    "pass_auc",
    "pass_brier",
    "pass_auc_box",
    "ms_per_frame",
]
LADDER_COLUMNS = [
    "direction",
    "step",
    "n",
    "coef_pct",
    "coef_pct_se",
    "t",
    "r2",
    "gain_pct",
    "defender_slope",
    "defender_t",
    "corr_baseline",
]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    parser.add_argument(
        "--no-figure",
        action="store_true",
        help="skip the one-frame figure and the timings (they read and clean one match)",
    )


# Steps 1 and 2: the comparison's model on the baseline's player-windows


def share_rows(tables: dict[str, pd.DataFrame], variant: str) -> pd.DataFrame:
    """A variant's player-windows in the baseline's windows: KEYS, load_per_min and share (% of the pitch)."""
    rows = player_windows(tables["per_minute"], WINDOW_MIN, BASELINE_STOPPAGE, areas=(variant,))
    analysed = (
        (rows["frames"] > 0)
        & (rows[f"snapshots_{variant}"] > 0)
        & ~rows["window_stoppage"]
        & (rows["minutes_on_pitch"] >= MIN_MINUTES)
    )
    columns = KEYS + ["load_per_min", f"share_pct_{variant}"]
    return rows.loc[analysed, columns].rename(columns={f"share_pct_{variant}": "share"})


def evaluate(frame: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """The comparison's statistics of one definition of share on the baseline's outfield
    player-windows (`frame`): the load coefficient per +10 load per minute in percentage points and
    as % of the mean share with its standard error, t, R², the out-of-sample gain from load, the
    defenders' slope (share ~ load + match) and the correlation with the baseline's share."""
    data = frame.merge(rows, on=KEYS)
    row = variant_row("", data, "share", "load_per_min")
    defenders = data[data["role"] == "Defender"].dropna(subset=["share", "load_per_min"])
    defenders = defenders.assign(load10=defenders["load_per_min"] / 10)
    fit = ols(defenders, "share", ["load10"], ["match"])
    return {
        "n": row["n"],
        "mean_share": row["mean_share"],
        "coef": row["coef"],
        "coef_pct": row["coef_pct"],
        "coef_pct_se": abs(row["coef_pct"] / row["t"]),
        "t": row["t"],
        "r2": row["r2"],
        "gain_pct": row["gain_pct"],
        "defender_slope": fit.params["load10"],
        "defender_t": fit.tvalues["load10"],
        "corr_baseline": data[["share", "share_pct_base"]].corr().iloc[0, 1],
    }


def team_rows(tables: dict[str, pd.DataFrame], variant: str, baseline_team: pd.DataFrame) -> dict:
    """Team level of a variant: how its home share agrees with the baseline's (in the baseline's windows),
    and the team regression home share ~ depth diff + load diff + match in TEAM_WINDOW_MIN-minute windows."""
    # Agreement with the baseline's team share
    shares = team_shares(tables["snapshots"], variant, WINDOW_MIN, BASELINE_STOPPAGE)
    home_shares = shares[shares["side"] == "Home"]
    both = baseline_team.merge(home_shares, on=["match", "window"], suffixes=("_base", ""))

    # The team regression in short windows
    keys = ["match", "side", "window"]
    teams = team_windows(tables["per_minute"], TEAM_WINDOW_MIN, STOPPAGE, roles=OUTFIELD)
    short = team_shares(tables["snapshots"], variant, TEAM_WINDOW_MIN, STOPPAGE)
    teams = teams.merge(short[keys + ["share"]], on=keys)
    home = teams[teams["side"] == "Home"].set_index(["match", "window"])
    away = teams[teams["side"] == "Away"].set_index(["match", "window"])
    pairs = pd.DataFrame(
        {
            "home_share": 100 * home["share"],
            "depth_diff": home["depth"] - away["depth"],
            "load_diff": home["load_per_player_min"] - away["load_per_player_min"],
        }
    )
    pairs = pairs.dropna().reset_index()
    fit = ols(pairs, "home_share", ["depth_diff", "load_diff"], ["match"])

    return {
        "team_corr": both[["share_base", "share"]].corr().iloc[0, 1],
        "team_mad": 100 * (both["share"] - both["share_base"]).abs().mean(),
        "team_depth_coef": fit.params["depth_diff"],
        "team_depth_t": fit.tvalues["depth_diff"],
        "team_load_coef": fit.params["load_diff"],
        "team_load_t": fit.tvalues["load_diff"],
        "team_r2": fit.rsquared,
        "team_n": fit.nobs,
    }


def ladder_table(frame: pd.DataFrame, tables: dict[str, dict]) -> pd.DataFrame:
    """Step 1: the statistics of every step of LADDER."""
    rows = []
    for direction, steps in LADDER.items():
        for step, config, variant in steps:
            statistics = evaluate(frame, share_rows(tables[config.name], variant))
            rows.append({"direction": direction, "step": step, **statistics})
    return pd.DataFrame(rows)


def model_table(frame: pd.DataFrame, tables: dict[str, dict]) -> pd.DataFrame:
    """Step 2: every model and goalkeeper setting, on the player-windows and at team level."""
    baseline_snapshots = tables[BASELINE.name]["snapshots"]
    baseline_team = team_shares(baseline_snapshots, "voronoi", WINDOW_MIN, BASELINE_STOPPAGE)
    baseline_team = baseline_team[baseline_team["side"] == "Home"][["match", "window", "share"]]

    rows = []
    for (model, gk), (config, variant) in SOURCES.items():
        model_tables = tables[config.name]
        rows.append(
            {
                "model": MODEL_NAMES[model],
                "goalkeepers": gk,
                "snapshot_s": config.variants[variant].sample_s,
                **evaluate(frame, share_rows(model_tables, variant)),
                **team_rows(model_tables, variant, baseline_team),
            }
        )
    return pd.DataFrame(rows)


# Step 3: the pass test


def pass_table(tables: dict[str, dict]) -> pd.DataFrame:
    """The passes with an end point and the passing team's control of it under every model: control_<model> with the
    goalkeepers in, control_<model>_gk_out without them. The passes come from the model's restored trajectories."""
    keys = ["match", "half", "event"]
    passes = tables[MODEL.name]["passes"]

    gk_out = tables[GK_OUT.name]["passes"]
    controls = [column for column in gk_out if column.startswith("control_")]
    gk_out = gk_out[keys + controls].rename(columns={c: f"{c}_gk_out" for c in controls})

    others = tables[PROBABILISTIC.name]["passes"]
    others = others[keys + [column for column in others if column.startswith("control_")]]

    passes = passes.merge(gk_out, on=keys).merge(others, on=keys)
    return passes[passes["end_status"] == "ok"].reset_index(drop=True)


def subsets(passes: pd.DataFrame) -> dict[str, np.ndarray]:
    """The groups of passes the test is scored on."""
    zone = passes["end_zone"]
    return {
        "all passes": np.ones(len(passes), bool),
        "ending in the opponent's box": (zone == "opponent box").to_numpy(),
        "ending in the passer's own box": (zone == "own box").to_numpy(),
        "crosses": passes["cross"].astype(bool).to_numpy(),
    }


def _auc(y: np.ndarray, x: np.ndarray) -> float:
    """Probability that a completed pass gets more control than an unsuccessful one (ties: 1/2)."""
    completed, failed = y.sum(), len(y) - y.sum()
    if not completed or not failed:
        return np.nan
    return (rankdata(x)[y == 1].sum() - completed * (completed + 1) / 2) / (completed * failed)


def _lomo_binned(x: np.ndarray, y: np.ndarray, match: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Every pass's completion rate among the other matches' passes in its bin of x (their overall
    rate where the bin is empty): a calibrated, out-of-sample probability."""
    out = np.empty(len(y))
    bins = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
    for held_out in np.unique(match):
        test = match == held_out
        hits = np.bincount(bins[~test], weights=y[~test], minlength=len(edges) - 1)
        counts = np.bincount(bins[~test], minlength=len(edges) - 1)
        rate = np.where(counts > 0, hits / np.maximum(counts, 1), y[~test].mean())
        out[test] = rate[bins[test]]
    return out


def scores(y: np.ndarray, x: np.ndarray, match: np.ndarray) -> dict:
    """AUC, Brier score and log-loss of probabilities x for outcomes y, and the Brier score once x
    is recalibrated out of sample (_lomo_binned on CONTROL_BINS)."""
    known = np.isfinite(x)
    y, x, match = y[known], x[known], match[known]
    clipped = np.clip(x, EPS, 1 - EPS)
    recalibrated = _lomo_binned(x, y, match, CONTROL_BINS)
    return {
        "passes": len(y),
        "completed_pct": 100 * y.mean(),
        "auc": _auc(y, x),
        "brier": np.mean((x - y) ** 2),
        "log_loss": -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)),
        "brier_recalibrated": np.mean((recalibrated - y) ** 2),
    }


def calibration_curve(x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Mean control and completion rate in every bin of CONTROL_BINS holding at least 10 passes."""
    bins = np.clip(np.digitize(x, CONTROL_BINS[1:-1]), 0, len(CONTROL_BINS) - 2)
    curve = (
        pd.DataFrame({"bin": bins, "x": x, "y": y})
        .groupby("bin")
        .agg(predicted=("x", "mean"), observed=("y", "mean"), passes=("y", "size"))
    )
    curve = curve.reset_index()
    return curve[curve["passes"] >= 10]


def pass_test(passes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of every model and goalkeeper setting on every subset of passes, next to two benchmarks fitted out of
    sample (the completion rate alone; the rate by pass length decile), and the calibration curves of all passes. The
    completion rate gives every pass the same probability, so it ranks none: its AUC is 0.5 by definition (computed,
    it would drift from 0.5 only because the rate, fitted on the other matches, differs from match to match)."""
    y, match = passes["completed"].to_numpy(int), passes["match"].to_numpy()
    length = passes["length"].to_numpy(float)
    length_deciles = np.quantile(length, np.linspace(0, 1, 11))
    rate_elsewhere = {m: y[match != m].mean() for m in np.unique(match)}  # completion rate of the other matches
    benchmarks = {
        COMPLETION_RATE: np.array([rate_elsewhere[m] for m in match]),
        "pass length alone": _lomo_binned(length, y, match, length_deciles),
    }

    rows, curves = [], []
    for subset, mask in subsets(passes).items():
        for name, prediction in benchmarks.items():
            row = scores(y[mask], prediction[mask], match[mask])
            if name == COMPLETION_RATE:
                row["auc"] = 0.5
            rows.append({"subset": subset, "model": name, "goalkeepers": "", **row})

        for model, gk in SOURCES:
            x = passes[f"control_{model}" + ("" if gk == "in" else "_gk_out")].to_numpy(float)
            row = scores(y[mask], x[mask], match[mask])
            rows.append({"subset": subset, "model": MODEL_NAMES[model], "goalkeepers": gk, **row})
            if subset == "all passes":
                curve = calibration_curve(x, y)
                curves.append(curve.assign(model=MODEL_NAMES[model], goalkeepers=gk))

    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


# Step 4: one frame under every model, and the time each takes


def frame_figure(passes: pd.DataFrame, data_folder, path: Path) -> tuple[pd.Series, dict[str, float]]:
    """The one-frame figure, at the pass into a box whose end point the goalkeepers change most
    under arrival times, and every model's milliseconds per frame (model_timings) on that half."""
    into_box = passes[passes["end_zone"] == "opponent box"]
    change = (into_box["control_higgins"] - into_box["control_higgins_gk_out"]).abs()
    chosen = into_box.loc[change.idxmax()]

    # The match as the model's tables see it
    match, positions, roster, _ = prepare_match(chosen["match"], MODEL, data_folder)
    half, frame = chosen["half"], int(chosen["frame"])
    home, away, ball = positions[half]["Home"], positions[half]["Away"], positions[half]["Ball"]
    pitch = match.pitch
    home_v, away_v = MODEL.smoothing(home)[0], MODEL.smoothing(away)[0]
    velocity = dict(home_v=home_v, away_v=away_v)
    other_half = [positions[h][side] for h in positions if h != half for side in ("Home", "Away")]
    movement = fit_movement_model(other_half)
    home_out, keep_home = variant_players(home, roster, "Home", goalkeepers=False)
    away_out, keep_away = variant_players(away, roster, "Away", goalkeepers=False)
    velocity_out = dict(home_v=home_v[:, keep_home], away_v=away_v[:, keep_away])

    # Every model's control in that frame
    grid, frames, params = FIGURE_GRID, [frame], MODEL.variants["higgins"].params
    maps = {
        "Voronoi (baseline)": voronoi_control(home, away, pitch, frames, grid),
        "Fernández & Bornn": fernandez_bornn_control(home, away, ball, pitch, frames, grid, **velocity),
        "kernel density": kde_control(home, away, pitch, frames, movement, grid, **velocity),
        "Fujimura & Sugihara": fujimura_sugihara_control(home, away, pitch, frames, grid, **velocity),
        "arrival times (Higgins)": higgins_control(home, away, pitch, frames, grid, **velocity, **params),
        "arrival times, goalkeepers out": higgins_control(
            home_out, away_out, pitch, frames, grid, **velocity_out, **params
        ),
    }

    def tracked(xy):
        return ~np.isnan(xy.xy[frame].reshape(-1, 2)).any(axis=1)

    minute = PERIODS[half][0] + frame / home.framerate / 60
    outcome = "completed" if chosen["completed"] else "unsuccessful"
    plots.frame_models(
        {label: control[0] for label, control in maps.items()},
        baseline="Voronoi (baseline)",
        pitch=pitch,
        home=home.xy[frame].reshape(-1, 2)[tracked(home)],
        away=away.xy[frame].reshape(-1, 2)[tracked(away)],
        home_v=home_v[frame][tracked(home)],
        away_v=away_v[frame][tracked(away)],
        ball=ball.xy[frame, :2],
        pass_line=chosen[["x0", "y0", "x1", "y1"]].to_numpy(float),
        title="One frame, six definitions of pitch control",
        path=path,
        subtitle=f"{chosen['match'][-6:]}, minute {minute:.1f}: the pass into the box ({outcome}, "
        "dashed arrow) whose end point the goalkeepers change most. Red = home, blue = away.",
    )

    timing = model_timings(home, away, ball, pitch, frame, movement, velocity, params)
    return chosen, timing


def model_timings(
    home, away, ball, pitch, start: int, movement: dict, velocity: dict, params: dict
) -> dict[str, float]:
    """Milliseconds per frame of every model's areas on 1 m cells, over TIMED_FRAMES seconds, by model name
    (MODEL_NAMES)."""
    rate = round(home.framerate)
    frames = np.arange(start, min(start + TIMED_FRAMES * rate, len(home)), rate)  # one a second
    cells = cell_grid(pitch, 1.0)
    arrival = {name: value for name, value in params.items() if name != "t0_s"}
    calls = {
        "voronoi": lambda: voronoi_areas(home, away, pitch, frames, cells),
        "fb": lambda: fernandez_bornn_areas(home, away, ball, pitch, frames, cells, **velocity),
        "kde": lambda: kde_areas(home, away, pitch, frames, movement, cells, **velocity),
        "fs": lambda: fujimura_sugihara_areas(home, away, pitch, frames, cells, **velocity),
        "higgins": lambda: higgins_areas(home, away, pitch, frames, cells, **velocity, **arrival),
    }

    timing = {}
    for model, call in calls.items():
        started = time.perf_counter()
        call()
        timing[MODEL_NAMES[model]] = 1000 * (time.perf_counter() - started) / len(frames)
    return timing


# The final report


def final_report(
    frame: pd.DataFrame,
    tables: dict[str, dict],
    models: pd.DataFrame,
    pass_scores: pd.DataFrame,
    timing: dict[str, float],
) -> pd.DataFrame:
    """One row per model and goalkeeper setting, after the baseline's (REPORT_COLUMNS)."""
    baseline = {
        "model": "Voronoi (the baseline)",
        "goalkeepers": "in",
        "snapshot_s": BASELINE.variants["voronoi"].sample_s,
        **evaluate(frame, share_rows(tables[BASELINE.name], "voronoi")),
    }
    report = pd.concat([pd.DataFrame([baseline]), models], ignore_index=True)
    keys = list(zip(report["model"], report["goalkeepers"]))

    by_model = pass_scores.set_index(["model", "goalkeepers"])
    all_passes = by_model[by_model["subset"] == "all passes"]
    into_box = by_model[by_model["subset"] == "ending in the opponent's box"]
    report["pass_auc"] = [all_passes["auc"].get(key) for key in keys]
    report["pass_brier"] = [all_passes["brier"].get(key) for key in keys]
    report["pass_auc_box"] = [into_box["auc"].get(key) for key in keys]

    report["ms_per_frame"] = [timing.get(model) if gk == "in" else np.nan for model, gk in keys]
    return report[REPORT_COLUMNS]


def _markdown(table: pd.DataFrame, digits: int = 3) -> str:
    """A markdown table of `table`, numbers rounded."""
    cells = table.round(digits).astype(str).replace({"nan": "", "<NA>": ""})
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + " --- |" * len(table.columns)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in cells.to_numpy()])


def write_markdown(path: Path, results: dict[str, pd.DataFrame], windows: int, figure: str) -> None:
    """final_report.md: how to read it, then the final report, the ladder and the pass test."""
    passes = len(results["passes"])
    reading = (
        f"{windows} outfield player-windows of the baseline (0–30, 30–60, 60–90 min, 15 minutes on the pitch, its "
        f"roles) and {passes} passes. Load coefficient: share ~ load + role + match + window, % of the mean share per "
        "+10 load/min; defender slope: percentage points per +10 load/min (share ~ load + match); team: home share ~ "
        f"depth diff + load diff + match in {TEAM_WINDOW_MIN}-minute windows; pass AUC: how well the passing team's "
        "control of the end point tells completed passes from unsuccessful ones (0.5 = no better than chance). "
        "Voronoi and arrival times give each cell to one player; the probabilistic models give expected areas."
    )
    benchmark = (
        f"The {COMPLETION_RATE} gives every pass the same probability, the share "
        "completed in the other matches: its Brier score is the bar a model must beat "
        "to add any information, and its AUC is 0.5 by definition, as it ranks no pass."
    )
    sections = [
        "# Pitch-control models against the baseline",
        reading,
        "## Final report",
        _markdown(results["final_report"].rename(columns=LABELS)),
        "## Ladder",
        _markdown(results["ladder"][LADDER_COLUMNS].rename(columns=LABELS)),
        "## Pass test",
        benchmark,
        _markdown(results["pass_test"].rename(columns=LABELS)),
        "## One frame",
        figure,
    ]
    path.write_text("\n\n".join(sections) + "\n")


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    args.out.mkdir(parents=True, exist_ok=True)
    found = matches(args)
    tables = {}
    for config in CONFIGS:
        tables[config.name] = load_tables(found, config, args.data_folder, args.cache, args.overwrite)
    frame = baseline_windows(tables[BASELINE.name]).rename(columns={"role_base": "role"})
    frame = frame[frame["role"].isin(OUTFIELD)]

    # 1. The ladder
    results = {"ladder": ladder_table(frame, tables)}
    plots.ladder(
        results["ladder"].rename(columns={"coef_pct": "value", "coef_pct_se": "se"}),
        xlabel="load coefficient: % of the mean share per +10 load/min (95 % interval)",
        title="One choice at a time: what moves the load effect?",
        path=args.out / "ladder.png",
        subtitle=f"share ~ load + role + match + window on the baseline's {len(frame)} outfield "
        "player-windows; every row changes one choice of the row above (left) or of the model (right).",
    )

    # 2. Every model, goalkeepers in and out
    results["models"] = model_table(frame, tables)

    # 3. The pass test
    passes = pass_table(tables)
    results["passes"] = passes
    results["pass_test"], results["calibration"] = pass_test(passes)
    plots.calibration(
        results["calibration"],
        title="Pass test: is control a probability?",
        path=args.out / "calibration.png",
        subtitle=f"{len(passes)} passes and crosses of {passes['match'].nunique()} matches, "
        "restored trajectories; control of the end point in the frame of the pass.",
    )

    # 4. One frame, and the time each model takes
    timing, figure = {}, "Skipped (--no-figure)."
    if not args.no_figure:
        chosen, timing = frame_figure(passes, args.data_folder, args.out / "frame_models.png")
        figure = (
            f"frame_models.png: {chosen['match']}, {chosen['half']}, frame {chosen['frame']}, the "
            "pass into the box whose end point the goalkeepers change most under arrival times."
        )

    results["final_report"] = final_report(frame, tables, results["models"], results["pass_test"], timing)

    # Write everything under the report's column names
    write_markdown(args.out / "final_report.md", results, len(frame), figure)
    print_summary(results)
    save({name: table.rename(columns=LABELS) for name, table in results.items()}, args.out, ())
    return results


def print_summary(results: dict[str, pd.DataFrame]) -> None:
    """The ladder, the final report and the pass test on all passes, on the terminal."""
    shown = ["direction", "step", "coef_pct", "t", "r2", "defender_slope", "defender_t"]
    pass_scores = results["pass_test"]
    all_passes = pass_scores[pass_scores["subset"] == "all passes"].drop(columns="subset")
    summary = {
        "ladder": results["ladder"][shown],
        "final_report": results["final_report"],
        "pass_test (all passes)": all_passes,
    }
    for name, table in summary.items():
        print(f"\n{name}:\n{table.rename(columns=LABELS).round(3).to_string(index=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
