"""The model: does a player's load ∫|a|² dt per minute explain how much of the pitch they control?

Pitch control after Higgins et al. (2023): ball-in-play frames, 1 m cells, a snapshot a second. A
player's area is their Voronoi cell or the cells they reach first (arrival times, Appendix A.1); the
team's control is split by arrival times (Appendix A.2). Goalkeepers are in pitch control, as in the
baseline (--goalkeepers out reproduces the original notebook), but never rows of the regressions.
The final model is area ~ load + depth + role + match on 30-minute outfield player-windows.

Examples (from the repository root):
    python3 -m pipelines.model
    python3 -m pipelines.model --goalkeepers out --out outputs/model_gk_out
    python3 -m pipelines.model --window 15
    python3 -m pipelines.model --position-window 13 --velocity-window 13 --order 2
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis import plots
from analysis.regression import leave_one_group_out, line, ols
from analysis.windows import STOPPAGE_POLICIES, player_windows, team_shares, team_windows
from kinematics.kinematics import POSITION_WINDOW, SAVGOL_ORDER, VELOCITY_WINDOW
from pipelines.common import add_common_arguments, matches, save
from pipelines.match_tables import MODEL, MatchConfig, Smoothing, load_tables, sanity_report, with_goalkeepers
from preprocessing.roles import ROLE_ORDER

OUT = Path("outputs") / "model"
WINDOW_MIN, TEAM_WINDOW_MIN, MIN_MINUTES = 30, 5, 2.0
STOPPAGE = {"firstHalf": "fold", "secondHalf": "separate"}  # default stoppage-time policies
OUTFIELD = tuple(ROLE_ORDER[1:])
STATES = ["losing", "level", "winning"]
MIN_STATE_WINDOWS = {"player": 30, "team": 20}  # fewer windows in a score state are too few
AREA = "area_higgins"  # the final model's outcome: the area a player reaches first
LOAD_LABEL = "load per minute (∫a² dt / min)"
GK_NOTES = {
    "in": "goalkeepers in pitch control",
    "out": "goalkeepers left out of pitch control (Higgins et al. 2023, the original notebook)",
}
PRINTED = (
    "simple_baseline",
    "model_comparison",
    "final_model",
    "state_slopes",
    "team_models",
    "lomo_area",
    "audit",
    "sensitivity_table",
)


def config(args: argparse.Namespace, goalkeepers: str | None = None) -> MatchConfig:
    """The model's table configuration for these arguments (smoothing, arrival-time parameters,
    goalkeepers); `goalkeepers` ("in" / "out") overrides --goalkeepers."""
    higgins = replace(MODEL.variants["higgins"], params=dict(vmax=args.vmax, reaction_s=args.reaction, t0_s=args.t0))
    smoothing = Smoothing("double", args.position_window, args.velocity_window, args.order)
    model = replace(MODEL, smoothing=smoothing, variants={**MODEL.variants, "higgins": higgins})
    return with_goalkeepers(model, (goalkeepers or args.goalkeepers) == "in")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    parser.add_argument(
        "--goalkeepers",
        choices=GK_NOTES,
        default="in",
        help="goalkeepers in pitch control (default) or out, as in the original notebook",
    )
    parser.add_argument("--window", type=int, default=WINDOW_MIN, help=f"window length, minutes (default {WINDOW_MIN})")
    parser.add_argument(
        "--min-minutes",
        type=float,
        default=MIN_MINUTES,
        help=f"minutes on the pitch a player-window needs (default {MIN_MINUTES:g})",
    )
    for half, default in (("first", STOPPAGE["firstHalf"]), ("second", STOPPAGE["secondHalf"])):
        parser.add_argument(
            f"--{half}-half-stoppage",
            choices=STOPPAGE_POLICIES,
            default=default,
            help=f"{half}-half stoppage time: own window, folded into "
            f"the half's last window, or excluded (default {default})",
        )
    parser.add_argument(
        "--position-window",
        type=int,
        default=POSITION_WINDOW,
        help=f"Savitzky-Golay window of the positions, frames (default {POSITION_WINDOW})",
    )
    parser.add_argument(
        "--velocity-window",
        type=int,
        default=VELOCITY_WINDOW,
        help=f"Savitzky-Golay window of the velocity, frames (default {VELOCITY_WINDOW})",
    )
    parser.add_argument(
        "--order",
        type=int,
        default=SAVGOL_ORDER,
        help=f"Savitzky-Golay polynomial order (default {SAVGOL_ORDER})",
    )
    higgins = MODEL.variants["higgins"].params
    parser.add_argument(
        "--vmax",
        type=float,
        default=higgins["vmax"],
        help="arrival times: top speed, m/s (default %(default)s)",
    )
    parser.add_argument(
        "--reaction",
        type=float,
        default=higgins["reaction_s"],
        help="arrival times: reaction, s (default %(default)s)",
    )
    parser.add_argument(
        "--t0",
        type=float,
        default=higgins["t0_s"],
        help="split control: sigmoid scale t0, s (default %(default)s)",
    )


# Player-windows and the models fitted to them


def windows(tables: dict[str, pd.DataFrame], length: int, stoppage: dict[str, str], min_minutes: float) -> pd.DataFrame:
    """Player-windows with at least `min_minutes` on the pitch: both areas, the player's share of
    their team's area (area_share_pct, arrival times) and their team's shares of the pitch in the
    window (team_share_voronoi, team_share_higgins, team_split_share, own_att3, contested)."""
    rows = player_windows(tables["per_minute"], length, stoppage, areas=("voronoi", "higgins"))
    rows["area_share_pct"] = 100 * rows["share_in_team_higgins"]

    team_columns = {
        "voronoi": {"share": "team_share_voronoi"},
        "higgins": {
            "share": "team_share_higgins",
            "split_share": "team_split_share",
            "att3": "own_att3",
            "contested": "contested",
        },
    }
    keys = ["match", "side", "window"]
    for variant, columns in team_columns.items():
        shares = team_shares(tables["snapshots"], variant, length, stoppage)
        rows = rows.merge(shares[keys + list(columns)].rename(columns=columns), on=keys, how="left")

    return rows[rows["minutes_on_pitch"] >= min_minutes].reset_index(drop=True)


def outfield_rows(player_rows: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """The outfield player-windows with all of `columns` known."""
    outfield = player_rows[player_rows["role"].isin(OUTFIELD)]
    return outfield.dropna(subset=list(columns) or None).copy()


def compare_models(data: pd.DataFrame, y: str, subset: str) -> list[dict]:
    """Does load keep its coefficient once depth (territory) and role are in? One row per model."""
    specifications = {
        "load only": (["load_per_min"], ["match"]),
        "depth only": (["depth"], ["match"]),
        "load + depth": (["load_per_min", "depth"], ["match"]),
        "load + depth + role": (["load_per_min", "depth"], ["match", "role"]),
    }
    rows = []
    for name, (numeric, categorical) in specifications.items():
        fit = ols(data, y, numeric, categorical)
        rows.append(
            {
                "y": y,
                "subset": subset,
                "model": name,
                "n": fit.nobs,
                "R²": fit.rsquared,
                "load coef": fit.params.get("load_per_min"),
                "load t": fit.tvalues.get("load_per_min"),
            }
        )
    return rows


def lomo_table(data: pd.DataFrame, y: str) -> pd.DataFrame:
    """Leave-one-match-out MAE: the role mean (the baseline), then role with depth, load or both."""
    specifications = {
        "baseline: role mean": [],
        "role + depth": ["depth"],
        "role + load": ["load_per_min"],
        "role + depth + load": ["depth", "load_per_min"],
    }
    errors = {}
    for name, numeric in specifications.items():
        result = leave_one_group_out(data, y, numeric, ["role"])
        errors[name] = pd.Series(result["mae"].to_numpy(), index=result["match"].str[-6:])

    table = pd.DataFrame(errors).T
    table["mean"] = table.mean(axis=1)
    return table.reset_index(names="model")


def audit(outfield: pd.DataFrame, label: str) -> tuple[dict, pd.DataFrame]:
    """The final model's load coefficient with its conventional t and t clustered by player-in-match, player
    and match, plus residual checks; also the player-windows with their fitted values and residuals."""
    data = outfield.assign(player_match=outfield["match"] + "_" + outfield["pID"])
    terms = (["load_per_min", "depth"], ["role", "match"])
    fit = ols(data, AREA, *terms)

    row = {
        "variant": label,
        "n": fit.nobs,
        "load coef": fit.params["load_per_min"],
        "t conventional": fit.tvalues["load_per_min"],
    }
    clusters = {"player-in-match": "player_match", "player": "pID", "match": "match"}
    for name, cluster in clusters.items():
        clustered = ols(data, AREA, *terms, cluster=cluster)
        row[f"t by {name}"] = clustered.tvalues["load_per_min"]
        row[f"clusters {name}"] = data[cluster].nunique()
    row["corr(|resid|, fitted)"] = np.corrcoef(np.abs(fit.resid), fit.fitted)[0, 1]
    row["skew"] = stats.skew(fit.resid)
    row["excess kurtosis"] = stats.kurtosis(fit.resid)

    return row, data.assign(fitted=fit.fitted, resid=fit.resid)


def sensitivity_row(name: str, player_rows: pd.DataFrame) -> dict:
    """The final model's load coefficient (per +10 load per minute) and the out-of-sample gain."""
    data = outfield_rows(player_rows, AREA, "depth", "load_per_min")
    data["load10"] = data["load_per_min"] / 10
    fit = ols(data, AREA, ["load10", "depth"], ["role", "match"])
    mae_role = leave_one_group_out(data, AREA, ["depth"], ["role"])["mae"].mean()
    mae_load = leave_one_group_out(data, AREA, ["depth", "load10"], ["role"])["mae"].mean()
    mean_area = data[AREA].mean()
    return {
        "variant": name,
        "n": fit.nobs,
        "mean area": mean_area,
        "coef (m² per +10 load)": fit.params["load10"],
        "coef as % of mean area": 100 * fit.params["load10"] / mean_area,
        "t": fit.tvalues["load10"],
        "R²": fit.rsquared,
        "LOMO gain from load %": 100 * (mae_role - mae_load) / mae_role,
    }


# The sections of the analysis, each returning its tables


def simple_baseline(
    tables: dict[str, pd.DataFrame], outfield: pd.DataFrame, length: int, stoppage: dict[str, str]
) -> dict[str, pd.DataFrame]:
    """The brief's simple baseline: team shares, role means, the role mean's error, persistence."""
    team = team_shares(tables["snapshots"], "higgins", length, stoppage)
    share = 100 * team.pivot_table(index=["match", "window_start", "window"], columns="side", values="split_share")
    role_means = outfield.groupby(["role", "window_start", "window"]).agg(
        n=("pID", "size"),
        area_m2=(AREA, "mean"),
        share_in_team_pct=("area_share_pct", "mean"),
        load_per_min=("load_per_min", "mean"),
    )

    # Persistence: a player's area in one window against their area in the next
    order = outfield.groupby(["window_start", "window_stoppage"]).ngroup()  # the windows numbered in time order
    sequence = outfield.assign(order=order)
    following = sequence[["match", "pID", "order", AREA]].assign(order=sequence["order"] - 1)
    pairs = sequence.merge(following, on=["match", "pID", "order"], suffixes=("", "_next"))

    role_mean = outfield.groupby("role")[AREA].transform("mean")
    summary = {
        "mean home share %": share["Home"].mean(),
        "std home share across match-windows": share["Home"].std(),
        "in-sample MAE of the role mean (m²)": (outfield[AREA] - role_mean).abs().mean(),
        "persistence corr(area t, area t+1)": pairs[[AREA, f"{AREA}_next"]].corr().iloc[0, 1],
        "persistence pairs": len(pairs),
    }
    return {
        "team_share_by_window": share.reset_index(),
        "role_window_baseline": role_means.reset_index(),
        "simple_baseline": pd.DataFrame([summary]),
    }


def core_plots(outfield: pd.DataFrame, subtitle: str, out: Path) -> dict[str, pd.DataFrame]:
    """Area and share of the team's area against load, area against distance; R² by role."""
    plots.role_panels(
        outfield,
        x="load_per_min",
        y=AREA,
        xlabel=LOAD_LABEL,
        ylabel="controlled area (m², arrival times)",
        title="Controlled area vs load per minute",
        subtitle=subtitle,
        path=out / "area_vs_load.png",
    )
    plots.role_panels(
        outfield,
        x="load_per_min",
        y="share_in_team_higgins",
        xlabel=LOAD_LABEL,
        ylabel="share of own team's controlled area",
        title="Share of the team's area vs load per minute",
        subtitle=subtitle + " Shares sum to one within each team-window.",
        path=out / "team_share_vs_load.png",
    )
    plots.role_panels(
        outfield,
        x="dist_per_min",
        y=AREA,
        xlabel="distance covered per minute (m)",
        ylabel="controlled area (m²)",
        title="Controlled area vs distance per minute",
        subtitle=subtitle,
        path=out / "area_vs_distance.png",
    )

    rows = []
    for role, data in outfield.groupby("role"):
        row = {"role": role}
        for x in ("load_per_min", "dist_per_min", "depth"):
            row[f"R² area ~ {x}"] = line(data[x], data[AREA])["r2"]
        rows.append(row)
    return {"r2_by_role": pd.DataFrame(rows)}


def regressions(player_rows: pd.DataFrame, outfield: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load with territory (depth) and role; intensity (load) against volume; the final model."""
    share_rows = outfield_rows(player_rows, "area_share_pct", "depth", "load_per_min")
    comparison = compare_models(outfield, AREA, "pooled")
    comparison += compare_models(share_rows, "area_share_pct", "pooled")
    for role, data in outfield.groupby("role"):
        comparison += compare_models(data, AREA, role)

    volume = []
    specifications = {
        "distance only": ["dist_per_min"],
        "load only": ["load_per_min"],
        "load + distance": ["load_per_min", "dist_per_min"],
    }
    for name, numeric in specifications.items():
        fit = ols(outfield, AREA, numeric, ["match", "role"])
        for term in numeric:
            volume.append(
                {"model": name, "term": term, "coef": fit.params[term], "t": fit.tvalues[term], "R²": fit.rsquared}
            )

    final = ols(outfield, AREA, ["load_per_min", "depth"], ["match", "role"])
    final_table = final.table().reset_index(names="term").assign(R2=final.rsquared, n=final.nobs)
    return {
        "model_comparison": pd.DataFrame(comparison),
        "intensity_vs_volume": pd.DataFrame(volume),
        "final_model": final_table,
    }


def score_state(outfield: pd.DataFrame, length: int, out: Path) -> dict[str, pd.DataFrame]:
    """When is load spent, does the score change the area, does the load slope depend on it?"""
    load_by_state = outfield.pivot_table(index="role", columns="state", values="load_per_min", aggfunc="mean")
    states = [state for state in STATES if state in load_by_state]
    load_by_state = load_by_state.reindex(index=list(OUTFIELD), columns=states)
    plots.grouped_bars(
        load_by_state,
        ylabel="load per minute",
        title=f"Load per minute by role and score state ({length}-min windows)",
        path=out / "load_by_state.png",
    )

    with_state = ols(outfield, AREA, ["load_per_min", "depth"], ["match", "role", "state"])
    terms = with_state.table()
    terms = terms[terms.index.str.match("load|depth|state")]

    slopes = []
    for state in STATES:
        data = outfield[outfield["state"] == state]
        if len(data) < MIN_STATE_WINDOWS["player"]:
            slopes.append({"state": state, "n": len(data)})
            continue
        fit = ols(data, AREA, ["load_per_min", "depth"], ["match", "role"])
        slopes.append(
            {
                "state": state,
                "n": fit.nobs,
                "load coef": fit.params["load_per_min"],
                "load t": fit.tvalues["load_per_min"],
                "R²": fit.rsquared,
            }
        )

    state_model = terms.reset_index(names="term").assign(R2=with_state.rsquared, n=with_state.nobs)
    return {
        "load_by_state": load_by_state.reset_index(),
        "state_model": state_model,
        "state_slopes": pd.DataFrame(slopes),
    }


def team_level(
    tables: dict[str, pd.DataFrame], stoppage: dict[str, str], gk_note: str, out: Path
) -> dict[str, pd.DataFrame]:
    """Team share against territory and effort in short windows, overall and by score state."""
    keys = ["match", "side", "window"]
    teams = team_windows(tables["per_minute"], TEAM_WINDOW_MIN, stoppage, roles=OUTFIELD)
    shares = team_shares(tables["snapshots"], "higgins", TEAM_WINDOW_MIN, stoppage)
    teams = teams.merge(shares[keys + ["split_share", "att3"]], on=keys)

    # Home against away, and each team's forwards against the opposing defenders
    home = teams[teams["side"] == "Home"].set_index(["match", "window"])
    away = teams[teams["side"] == "Away"].set_index(["match", "window"])
    pairs = pd.DataFrame(
        {
            "home_share": home["split_share"],
            "load_diff": home["load_per_player_min"] - away["load_per_player_min"],
            "depth_diff": home["depth"] - away["depth"],
            "home_att3": home["att3"],
            "fwd_minus_def": home["load_Forward"] - away["load_Defender"],
            "away_att3": away["att3"],
            "away_fwd_minus_def": away["load_Forward"] - home["load_Defender"],
        }
    )
    pairs = pairs.dropna().reset_index()
    attack = pd.concat(
        [
            pairs[["fwd_minus_def", "home_att3"]].set_axis(["x", "y"], axis=1),
            pairs[["away_fwd_minus_def", "away_att3"]].set_axis(["x", "y"], axis=1),
        ],
        ignore_index=True,
    )
    plots.scatter_panels(
        [
            (teams["depth"], teams["split_share"], "team mean depth (m from own goal)", "team share of pitch"),
            (pairs["load_diff"], pairs["home_share"], "home − away load (per player-minute)", "home share of pitch"),
            (attack["x"], attack["y"], "own FWD load − opposing DEF load (per min)", "control of own attacking third"),
        ],
        title="Team share of the pitch against territory and effort",
        path=out / "team_level.png",
        subtitle=f"Split control (arrival times), {TEAM_WINDOW_MIN}-minute windows, outfield players; {gk_note}.",
    )

    models = []
    specifications = {
        "load diff only": ["load_diff"],
        "depth diff only": ["depth_diff"],
        "both": ["load_diff", "depth_diff"],
    }
    for name, numeric in specifications.items():
        fit = ols(pairs, "home_share", numeric, ["match"])
        for term in numeric:
            models.append(
                {
                    "model": name,
                    "term": term,
                    "coef": fit.params[term],
                    "t": fit.tvalues[term],
                    "R²": fit.rsquared,
                    "n": fit.nobs,
                }
            )

    # By score state
    teams["share_pct"] = 100 * teams["split_share"]
    measures = ["load_per_player_min", "depth", "share_pct"]
    state_means = teams.groupby("state")[measures].mean().reindex(STATES).reset_index()
    state_models = []
    for state in STATES:
        data = teams[teams["state"] == state].dropna(subset=measures)
        if len(data) < MIN_STATE_WINDOWS["team"]:
            state_models.append({"state": state, "n": len(data)})
            continue
        fit = ols(data, "share_pct", ["depth", "load_per_player_min"], ["match"])
        state_models.append(
            {
                "state": state,
                "n": fit.nobs,
                "depth coef": fit.params["depth"],
                "depth t": fit.tvalues["depth"],
                "load coef": fit.params["load_per_player_min"],
                "load t": fit.tvalues["load_per_player_min"],
                "R²": fit.rsquared,
            }
        )

    return {
        f"team_windows_{TEAM_WINDOW_MIN}min": teams,
        f"team_pairs_{TEAM_WINDOW_MIN}min": pairs,
        "team_models": pd.DataFrame(models),
        "team_state_means": state_means,
        "team_state_models": pd.DataFrame(state_models),
    }


def out_of_sample(player_rows: pd.DataFrame, outfield: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Leave one match out against the role mean, for the area and the share of the team's area."""
    share_rows = outfield_rows(player_rows, "area_share_pct", "depth", "load_per_min")
    return {"lomo_area": lomo_table(outfield, AREA), "lomo_share_in_team": lomo_table(share_rows, "area_share_pct")}


def residual_audit(outfield: pd.DataFrame, out: Path) -> dict[str, pd.DataFrame]:
    """Clustered errors and residual checks of the final model, also without stoppage time."""
    row_all, residuals = audit(outfield, "all windows")
    row_regular, _ = audit(outfield[~outfield["window_stoppage"]], "without stoppage-time windows")
    plots.residual_audit(
        residuals,
        title=f"Residuals of area ~ load + depth + role + match, {len(residuals)} outfield player-windows",
        path=out / "residual_audit.png",
    )

    residuals["load_quintile"] = pd.qcut(residuals["load_per_min"], 5)
    by_quintile = residuals.groupby("load_quintile", observed=True)["resid"].agg(["mean", "size"])
    shown = ["match", "window", "player", "role", "minutes_on_pitch", "load_per_min", "depth"]
    return {
        "audit": pd.DataFrame([row_all, row_regular]),
        "residuals_by_load_quintile": by_quintile.reset_index().astype({"load_quintile": str}),
        "largest_residuals": residuals.nlargest(6, "resid")[shown + [AREA, "fitted", "resid"]],
    }


def sensitivity_table(
    args: argparse.Namespace,
    tables: dict[str, pd.DataFrame],
    player_rows: pd.DataFrame,
    stoppage: dict[str, str],
) -> pd.DataFrame:
    """The final model's load coefficient under other analysis choices and goalkeeper setting."""
    window = args.window
    rows = []
    for minutes in sorted({window // 2, window, window + window // 2}):
        rows.append(sensitivity_row(f"window {minutes} min", windows(tables, minutes, stoppage, args.min_minutes)))

    on_pitch, stoppage_time = player_rows["minutes_on_pitch"], player_rows["window_stoppage"]
    subsets = {
        f"{window} min, >= 15 min on the pitch": on_pitch >= 15,
        f"{window} min, full windows (>= {window - 2} min)": on_pitch >= window - 2,
        f"{window} min, without stoppage-time windows": ~stoppage_time,
        f"{window} min, first hour only": (player_rows["window_start"] < 60) & ~stoppage_time,
    }
    for name, keep in subsets.items():
        rows.append(sensitivity_row(name, player_rows[keep]))

    events = tables["events"]
    red = events.loc[events["type"] == "red_card", "match"].unique()
    if len(red):
        name = f"{window} min, without matches with a red card ({', '.join(m[-6:] for m in red)})"
        rows.append(sensitivity_row(name, player_rows[~player_rows["match"].isin(red)]))

    other = "out" if args.goalkeepers == "in" else "in"
    other_tables = load_tables(matches(args), config(args, other), args.data_folder, args.cache, args.overwrite)
    other_rows = windows(other_tables, window, stoppage, args.min_minutes)
    rows.append(sensitivity_row(f"{window} min, {GK_NOTES[other]}", other_rows))

    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    args.out.mkdir(parents=True, exist_ok=True)
    stoppage = {"firstHalf": args.first_half_stoppage, "secondHalf": args.second_half_stoppage}
    tables = load_tables(matches(args), config(args), args.data_folder, args.cache, args.overwrite)
    print(sanity_report(tables))
    gk_note = GK_NOTES[args.goalkeepers]
    print(f"\nNote: {gk_note}; the baseline includes them.")

    player_rows = windows(tables, args.window, stoppage, args.min_minutes)
    outfield = outfield_rows(player_rows, AREA, "depth", "load_per_min")
    subtitle = (
        f"{args.window}-min windows, {len(outfield)} outfield "
        f"player-windows, {outfield['match'].nunique()} matches; {gk_note}."
    )

    results = {"player_windows": player_rows}
    results |= simple_baseline(tables, outfield, args.window, stoppage)
    results |= core_plots(outfield, subtitle, args.out)
    results |= regressions(player_rows, outfield)
    results |= score_state(outfield, args.window, args.out)
    results |= team_level(tables, stoppage, gk_note, args.out)
    results |= out_of_sample(player_rows, outfield)
    results |= residual_audit(outfield, args.out)
    results["sensitivity_table"] = sensitivity_table(args, tables, player_rows, stoppage)

    save(results, args.out, PRINTED)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
