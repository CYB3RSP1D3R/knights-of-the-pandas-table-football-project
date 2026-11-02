"""The baseline: is acceleration-based load associated with a larger share of the pitch, for a player or a team?

Kept as published. Tracks cleaned by blanking impossible steps (preprocessing.speed_jumps); load from positions
smoothed once and differentiated (kinematics.gradient_kinematics); Euclidean Voronoi shares on 2 m cells every
10 s over all frames, the goalkeepers owning space too. Windows 0–30, 30–60, 60–90 on the match clock:
first-half stoppage time is left out and the second half's is its own window (90+), kept in the player table
but not analysed. Player-windows need 15 minutes on the pitch. The tables keep the published column names.

Examples (from the repository root):
    python3 -m pipelines.baseline
    python3 -m pipelines.baseline --sg-window 25 --sg-order 3 --out outputs/baseline_sg25
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import plots
from analysis.regression import leave_one_group_out, line, ols
from analysis.windows import BASELINE_STOPPAGE, player_windows, team_shares, team_windows
from kinematics.kinematics import GRADIENT_ORDER, GRADIENT_WINDOW
from pipelines.common import add_common_arguments, matches, save
from pipelines.match_tables import BASELINE, MatchConfig, Smoothing, load_tables, sanity_report

OUT = Path("outputs") / "baseline"
WINDOW_MIN = 30
MIN_MINUTES = 15.0
SHARE = "share_pct_voronoi"
PLAYER_COLUMNS = {  # this pipeline's names -> the published table's
    "match": "match_id",
    "side": "team_side",
    "team": "team_name",
    "xID": "xID",
    "window": "window",
    "player": "player",
    "position": "position",
    "role": "position_group",
    "load": "total_load",
    "minutes_on_pitch": "duration_min",
    "frames": "valid_kinematic_frames",
    "load_per_min": "load_per_min",
    "share_pct_voronoi": "mean_pitch_share_pct",
    "area_voronoi": "mean_area_m2",
    "snapshots_voronoi": "pitch_snapshots",
    "pID": "pID",
}
TEAM_COLUMNS = {  # this pipeline's names -> the published team table's
    "match": "match_id",
    "side": "team_side",
    "team": "team_name",
    "window": "window",
    "load": "total_team_load",
    "minutes_on_pitch": "total_player_minutes",
    "load_per_player_min": "team_load_per_player_min",
    "mean_team_pitch_share_pct": "mean_team_pitch_share_pct",
    "snapshots": "snapshots",
}
POOLED = {  # the pooled regressions of share on load: name -> categorical controls
    "Load only": [],
    "Load + Position": ["role"],
    "Load + Position + Match + Window": ["role", "match", "window"],
}
LOMO = {  # the leave-one-match-out models: name -> (numeric, categorical) terms
    "A: Position only": ([], ["role"]),
    "B: Position + Load": (["load_per_min"], ["role"]),
    "C: Position + Load + Window": (["load_per_min"], ["role", "window"]),
}
PRINTED = (
    "position_correlations",
    "pooled_model_comparison",
    "clustered_se_comparison",
    "outfield_sensitivity",
    "heldout_model_summary",
    "team_relationship",
    "forward_defender_model",
)


def config(args: argparse.Namespace) -> MatchConfig:
    """The baseline's table configuration, with the smoothing of --sg-window and --sg-order."""
    return replace(BASELINE, smoothing=Smoothing("gradient", args.sg_window, order=args.sg_order))


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    parser.add_argument(
        "--sg-window",
        type=int,
        default=GRADIENT_WINDOW,
        help=f"Savitzky-Golay window of the positions, frames (default {GRADIENT_WINDOW})",
    )
    parser.add_argument(
        "--sg-order",
        type=int,
        default=GRADIENT_ORDER,
        help=f"Savitzky-Golay polynomial order (default {GRADIENT_ORDER})",
    )
    parser.add_argument(
        "--min-minutes",
        type=float,
        default=MIN_MINUTES,
        help=f"minutes on the pitch a player-window needs (default {MIN_MINUTES:g})",
    )


# The baseline's tables


def player_tables(tables: dict[str, pd.DataFrame], min_minutes: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every player-window with load and pitch share (90+ included), and those analysed: regular
    windows with `min_minutes` on the pitch."""
    rows = player_windows(tables["per_minute"], WINDOW_MIN, BASELINE_STOPPAGE, areas=("voronoi",))
    rows = rows[(rows["frames"] > 0) & (rows["snapshots_voronoi"] > 0)]
    rows = rows.sort_values(["match", "side", "team", "xID", "window"])
    analysed = rows[~rows["window_stoppage"] & (rows["minutes_on_pitch"] >= min_minutes)].copy()
    analysed["player_key"] = analysed["match"] + "_" + analysed["side"] + "_" + analysed["xID"].astype(str)
    return rows, analysed


def team_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per team and regular window: load per player-minute of all players, mean team share,
    the opponent's load, the relative load and the pitch advantage (share - 50 %)."""
    load = team_windows(tables["per_minute"], WINDOW_MIN, BASELINE_STOPPAGE)
    share = team_shares(tables["snapshots"], "voronoi", WINDOW_MIN, BASELINE_STOPPAGE)
    keys = ["match", "side", "window"]
    teams = load.merge(share[keys + ["share", "snapshots"]], on=keys, validate="one_to_one")
    teams = teams[~teams["window_stoppage"]].copy()

    teams["mean_team_pitch_share_pct"] = 100 * teams["share"]
    combined = teams.groupby(["match", "window"])["load_per_player_min"].transform("sum")
    teams["combined_load"] = combined
    teams["opponent_load"] = teams["combined_load"] - teams["load_per_player_min"]
    teams["relative_load"] = teams["load_per_player_min"] - teams["opponent_load"]
    teams["pitch_advantage"] = teams["mean_team_pitch_share_pct"] - 50
    return teams.sort_values(["match", "side", "team", "window"])


# The analyses, each returning its tables


def correlations_by_role(analysed: pd.DataFrame) -> pd.DataFrame:
    """Per role: correlation and simple regression of share on load."""
    rows = []
    for role, data in analysed.groupby("role"):
        fit = line(data["load_per_min"], data[SHARE])
        rows.append(
            {
                "Position": role,
                "N": fit["n"],
                "Pearson r": fit["r"],
                "Correlation p-value": fit["p"],
                "Regression slope": fit["slope"],
                "Regression p-value": fit["p"],  # in a simple regression, the same as r's
                "R-squared": fit["r2"],
            }
        )
    return pd.DataFrame(rows)


def pooled_regressions(analysed: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Share on load pooled over the players: with the controls of POOLED; the fullest model with
    conventional and player-in-match clustered errors; and without the goalkeepers."""
    fits = {name: ols(analysed, SHARE, ["load_per_min"], controls) for name, controls in POOLED.items()}
    comparison = [
        {
            "Model": name,
            "N": fit.nobs,
            "Load coefficient": fit.params["load_per_min"],
            "Load p-value": fit.pvalues["load_per_min"],
            "R-squared": fit.rsquared,
            "Adjusted R-squared": fit.rsquared_adj,
        }
        for name, fit in fits.items()
    ]

    full = list(POOLED)[-1]
    clustered = ols(analysed, SHARE, ["load_per_min"], POOLED[full], cluster="player_key")
    errors = []
    for label, fit, clusters in (
        ("Conventional OLS", fits[full], None),
        ("Clustered by player-in-match", clustered, analysed["player_key"].nunique()),
    ):
        errors.append(
            {
                "Model": label,
                "Load coefficient": fit.params["load_per_min"],
                "Standard error": fit.bse["load_per_min"],
                "p-value": fit.pvalues["load_per_min"],
                "R-squared": fit.rsquared,
                "Clusters": clusters,
            }
        )

    outfield = analysed[analysed["role"] != "Goalkeeper"]
    fit = ols(outfield, SHARE, ["load_per_min"], POOLED[full], cluster="player_key")
    sensitivity = {
        "N": fit.nobs,
        "Load coefficient": fit.params["load_per_min"],
        "Load p-value": fit.pvalues["load_per_min"],
        "R-squared": fit.rsquared,
    }
    return {
        "pooled_model_comparison": pd.DataFrame(comparison),
        "clustered_se_comparison": pd.DataFrame(errors),
        "outfield_sensitivity": pd.DataFrame([sensitivity]),
    }


def held_out(analysed: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The LOMO models fitted on all matches but one and tested on it, per match and on average."""
    results = []
    for name, (numeric, categorical) in LOMO.items():
        result = leave_one_group_out(analysed, SHARE, numeric, categorical)
        columns = {"match": "Test match", "n": "N", "mae": "MAE", "rmse": "RMSE"}
        results.append(result.assign(Model=name).rename(columns=columns))
    results = pd.concat(results, ignore_index=True)[["Model", "Test match", "N", "MAE", "RMSE"]]

    summary = results.groupby("Model").agg(Mean_MAE=("MAE", "mean"), Mean_RMSE=("RMSE", "mean"), SD_MAE=("MAE", "std"))
    return {"heldout_model_results": results, "heldout_model_summary": summary.sort_values("Mean_MAE").reset_index()}


def team_relationship(teams: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The team tables, and relative load against pitch advantage on the home rows (the away rows mirror them)."""
    share_sum = teams.groupby(["match", "window"])["mean_team_pitch_share_pct"].sum()
    if not np.allclose(share_sum, 100, atol=0.1):
        raise AssertionError(f"team shares do not sum to 100 %: {share_sum.min():.3f} to {share_sum.max():.3f}")

    relative = {
        **TEAM_COLUMNS,
        "combined_load": "combined_load",
        "opponent_load": "opponent_load",
        "relative_load": "relative_load",
        "pitch_advantage": "pitch_advantage",
    }
    home = teams[teams["side"] == "Home"]
    fit = line(home["relative_load"], home["pitch_advantage"])
    relationship = {
        "Match-window pairs": fit["n"],
        "Pearson r": fit["r"],
        "p-value": fit["p"],
        "Regression slope": fit["slope"],
        "R-squared": fit["r2"],
    }
    return {
        "team_window_baseline": teams.rename(columns=TEAM_COLUMNS)[list(TEAM_COLUMNS.values())],
        "team_relative_exertion": teams.rename(columns=relative)[list(relative.values())],
        "team_relationship": pd.DataFrame([relationship]),
    }


def forwards_against_defenders(teams: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Each team's forwards' load against the opposing defenders' load, and the gap against the
    team's pitch advantage; also the table behind the figure."""
    keys = ["match", "window", "side"]
    opponents = teams[keys + ["load_Defender"]].assign(side=teams["side"].map({"Home": "Away", "Away": "Home"}))
    gaps = teams[keys + ["load_Forward", "mean_team_pitch_share_pct"]].merge(opponents, on=keys)
    gaps = gaps.rename(columns={"load_Forward": "forward_load", "load_Defender": "opponent_defender_load"})
    gaps = gaps.dropna(subset=["forward_load", "opponent_defender_load"])
    gaps["forward_defender_gap"] = gaps["forward_load"] - gaps["opponent_defender_load"]
    gaps = gaps.sort_values(keys)
    published = ["match_id", "window", "team_side", "forward_load", "opponent_defender_load"]
    renamed = gaps.rename(columns={"match": "match_id", "side": "team_side"})
    comparison = renamed[published + ["forward_defender_gap", "mean_team_pitch_share_pct"]]

    gaps["pitch_advantage"] = gaps["mean_team_pitch_share_pct"] - 50
    fit = line(gaps["forward_defender_gap"], gaps["pitch_advantage"])
    adjusted = ols(gaps, "pitch_advantage", ["forward_defender_gap"], ["match", "window"])
    model = {
        "Observations": fit["n"],
        "Pearson r": fit["r"],
        "Pearson p-value": fit["p"],
        "Adjusted slope (match + window)": adjusted.params["forward_defender_gap"],
        "Adjusted p-value": adjusted.pvalues["forward_defender_gap"],
        "R-squared": adjusted.rsquared,
    }
    tables = {"forward_defender_comparison": comparison, "forward_defender_model": pd.DataFrame([model])}
    return gaps, tables


def figures(analysed: pd.DataFrame, teams: pd.DataFrame, held: pd.DataFrame, gaps: pd.DataFrame, out: Path) -> None:
    """The published figures 1 to 4."""
    plots.role_facets(
        analysed,
        x="load_per_min",
        y=SHARE,
        xlabel="Athlete load per minute",
        ylabel="Mean pitch-control share (%)",
        title="Individual exertion vs. pitch control",
        path=out / "figure1_individual_relationship.png",
    )
    plots.regression_scatter(
        teams[teams["side"] == "Home"],
        x="relative_load",
        y="pitch_advantage",
        xlabel="Home load − away load (per player-minute)",
        ylabel="Home pitch-control advantage (percentage points)",
        title="Relative team exertion vs. pitch-control advantage",
        path=out / "figure2_team_relationship.png",
    )
    mean_errors = held.groupby("Model", as_index=False)["MAE"].mean()
    plots.lomo_bars(
        mean_errors.rename(columns={"Model": "model", "MAE": "mae"}),
        path=out / "figure3_baseline_comparison.png",
    )
    plots.regression_scatter(
        gaps,
        x="forward_defender_gap",
        y="pitch_advantage",
        xlabel="Forward load − opponent defender load (per player-minute)",
        ylabel="Team pitch-control advantage (percentage points)",
        title="Forwards' exertion vs opposing defenders and team pitch control",
        path=out / "figure4_forward_defender.png",
    )


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    args.out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(matches(args), config(args), args.data_folder, args.cache, args.overwrite)
    print(sanity_report(tables))

    rows, analysed = player_tables(tables, args.min_minutes)
    print(f"\nplayer-windows {len(rows)}, analysed {len(analysed)} (regular windows, >= {args.min_minutes:g} min)")
    published = list(PLAYER_COLUMNS.values())
    teams = team_table(tables)
    gaps, forward_tables = forwards_against_defenders(teams)

    results = {
        "player_window_baseline": rows.rename(columns=PLAYER_COLUMNS)[published],
        f"player_analysis_{args.min_minutes:g}min": analysed.rename(columns=PLAYER_COLUMNS)[published],
        "position_correlations": correlations_by_role(analysed),
    }
    results |= pooled_regressions(analysed)
    results |= held_out(analysed)
    results |= team_relationship(teams)
    results |= forward_tables

    save(results, args.out, PRINTED, digits=4)
    figures(analysed, teams, results["heldout_model_results"], gaps, args.out)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
