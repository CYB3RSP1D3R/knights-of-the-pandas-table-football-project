"""The model against the baseline: the same player-windows, several definitions of pitch share.

The two pipelines differ in cleaning, smoothing, frames (all vs ball in play), cells (2 m vs 1 m) and sampling (10 s vs
1 s). The model is shown with the goalkeepers in pitch control, as the baseline has them, and out, as in the original
notebook (after Higgins et al. 2023). Everything is put in the baseline's windows (0–30, 30–60, 60–90, 15 minutes on
the pitch) and joined on match, side, player and window: outfield players, in the baseline's roles as in the original
notebook (--roles model takes the model's, where DLM/DRM are midfielders). pipelines.evaluation goes further.

Example (from the repository root):
    python3 -m pipelines.comparison
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import plots
from analysis.regression import leave_one_group_out, line, ols
from analysis.windows import BASELINE_STOPPAGE, player_windows, team_windows
from pipelines.baseline import MIN_MINUTES, WINDOW_MIN, team_table
from pipelines.common import add_common_arguments, matches, save
from pipelines.match_tables import BASELINE, MODEL, load_tables, with_goalkeepers
from preprocessing.roles import ROLE_ORDER

OUT = Path("outputs") / "comparison"
OUTFIELD = tuple(ROLE_ORDER[1:])
KEYS = ["match", "side", "pID", "window"]
ROLE_COLUMNS = {"baseline": "role_base", "model": "role"}
GOALKEEPERS = {"in": "", "out": "_gk_out"}  # the model's goalkeeper setting -> its columns' suffix
SHARES = ["share_pct_voronoi", "share_pct_higgins", "share_in_team_pct"]
VARIANTS = [  # the definitions of share: (name, share column, load column)
    ("baseline: Voronoi, GK in, all frames", "share_pct_base", "load_per_min_base"),
    ("model: Voronoi, GK in, in play", "share_pct_voronoi", "load_per_min_model"),
    ("model: arrival times, GK in, in play", "share_pct_higgins", "load_per_min_model"),
    ("model: arrival times, share of own team, GK in", "share_in_team_pct", "load_per_min_model"),
    ("model: Voronoi, GK out, in play", "share_pct_voronoi_gk_out", "load_per_min_model"),
    ("model: arrival times, GK out, in play", "share_pct_higgins_gk_out", "load_per_min_model"),
    ("model: arrival times, share of own team, GK out", "share_in_team_pct_gk_out", "load_per_min_model"),
]
SAME_SCALE = [variant for variant in VARIANTS if variant[1].startswith("share_pct")]  # shares of the pitch

MASTER_COLUMNS = {  # variant_row's keys -> the master table's columns
    "variant": "variant",
    "n": "n",
    "mean_share": "mean share",
    "coef": "coef (pp per +10 load)",
    "coef_pct": "coef as % of mean share",
    "t": "t",
    "r2": "R²",
    "mae_role": "LOMO MAE role",
    "mae_role_load": "LOMO MAE role+load",
    "gain_pct": "gain from load %",
    **{f"slope_{role.lower()}": f"slope {role}, no controls" for role in OUTFIELD},
}
PRINTED = ("pipeline_agreement", "comparison_master_table", "team_depth_models")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    parser.add_argument(
        "--roles",
        choices=ROLE_COLUMNS,
        default="baseline",
        help="role grouping: the baseline's (DLM/DRM are defenders; default, "
        "as in the original notebook) or the model's (DLM/DRM are midfielders)",
    )


# The player-windows of both pipelines


def baseline_windows(base: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The baseline's player-windows as it analyses them (0–30, 30–60, 60–90; 15 minutes on the
    pitch): KEYS, player, role_base, minutes_base, load_per_min_base and share_pct_base."""
    rows = player_windows(base["per_minute"], WINDOW_MIN, BASELINE_STOPPAGE, areas=("voronoi",))
    analysed = (
        (rows["frames"] > 0)
        & (rows["snapshots_voronoi"] > 0)
        & ~rows["window_stoppage"]
        & (rows["minutes_on_pitch"] >= MIN_MINUTES)
    )
    columns = {
        "role": "role_base",
        "minutes_on_pitch": "minutes_base",
        "load_per_min": "load_per_min_base",
        "share_pct_voronoi": "share_pct_base",
    }
    return rows.loc[analysed, KEYS + ["player", *columns]].rename(columns=columns)


def both_pipelines(base: dict[str, pd.DataFrame], models: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """The baseline's player-windows joined with the model's, in the baseline's windows, for every
    goalkeeper setting of `models` ("in" / "out" -> tables): the model's role, minutes_on_pitch,
    load_per_min_model and depth, and its SHARES with the setting's suffix (GOALKEEPERS)."""
    both = baseline_windows(base)
    for i, (gk, tables) in enumerate(models.items()):
        areas = ("voronoi", "higgins")
        rows = player_windows(tables["per_minute"], WINDOW_MIN, BASELINE_STOPPAGE, areas=areas)
        rows = rows[~rows["window_stoppage"] & (rows["minutes_on_pitch"] >= MIN_MINUTES)].copy()
        rows["share_in_team_pct"] = 100 * rows["share_in_team_higgins"]
        shares = {share: share + GOALKEEPERS[gk] for share in SHARES}
        rows = rows.rename(columns={"load_per_min": "load_per_min_model", **shares})

        columns = list(shares.values())
        if i == 0:  # the same whatever the goalkeepers
            columns += ["role", "minutes_on_pitch", "load_per_min_model", "depth"]
        both = both.merge(rows[KEYS + columns], on=KEYS, how="inner")
    return both


def variant_row(name: str, data: pd.DataFrame, y: str, x: str) -> dict:
    """One line of the master table (keys of MASTER_COLUMNS): the load coefficient per +10 load per
    minute (share ~ load + role + match + window) and as % of the mean share, its t, R², the
    out-of-sample gain from load, and the slopes within roles without controls."""
    data = data.dropna(subset=[y, x]).assign(load10=lambda t: t[x] / 10)
    fit = ols(data, y, ["load10"], ["role", "match", "window"])
    mae_role = leave_one_group_out(data, y, [], ["role"])["mae"].mean()
    mae_load = leave_one_group_out(data, y, ["load10"], ["role"])["mae"].mean()
    mean_share = data[y].mean()

    row = {
        "variant": name,
        "n": fit.nobs,
        "mean_share": mean_share,
        "coef": fit.params["load10"],
        "coef_pct": 100 * fit.params["load10"] / mean_share,
        "t": fit.tvalues["load10"],
        "r2": fit.rsquared,
        "mae_role": mae_role,
        "mae_role_load": mae_load,
        "gain_pct": 100 * (mae_role - mae_load) / mae_role,
    }
    for role in OUTFIELD:
        in_role = data[data["role"] == role]
        slope = line(in_role["load10"], in_role[y])["slope"] if len(in_role) > 2 else np.nan
        row[f"slope_{role.lower()}"] = slope
    return row


# The sections of the comparison


def agreement(both: pd.DataFrame, outfield: pd.DataFrame, out: Path) -> pd.DataFrame:
    """How close the two pipelines are on the same player-windows: their loads and shares."""

    def corr(a: str, b: str) -> float:
        return outfield[[a, b]].corr().iloc[0, 1]

    row = {
        "player-windows in both": len(both),
        "outfield": len(outfield),
        "corr(load baseline, load model)": corr("load_per_min_base", "load_per_min_model"),
        "mean load baseline": outfield["load_per_min_base"].mean(),
        "mean load model": outfield["load_per_min_model"].mean(),
    }
    shares = {"Voronoi": "share_pct_voronoi", "arrival times": "share_pct_higgins"}
    for gk, suffix in GOALKEEPERS.items():
        for name, share in shares.items():
            column = f"corr(share baseline, {name} model, GK {gk})"
            row[column] = corr("share_pct_base", share + suffix)

    plots.scatter_panels(
        [
            (
                outfield["load_per_min_base"],
                outfield["load_per_min_model"],
                "load per minute: baseline",
                "load per minute: model",
            ),
            (
                outfield["share_pct_base"],
                outfield["share_pct_voronoi"],
                "Voronoi share %: baseline (GK in)",
                "Voronoi share %: model (GK in, in play)",
            ),
            (
                outfield["share_pct_base"],
                outfield["share_pct_voronoi_gk_out"],
                "Voronoi share %: baseline (GK in)",
                "Voronoi share %: model (GK out, in play)",
            ),
        ],
        title="Same players, same windows: how different are the two pipelines?",
        path=out / "pipeline_agreement.png",
        diagonal=True,
    )
    return pd.DataFrame([row])


def master_table(outfield: pd.DataFrame) -> pd.DataFrame:
    """The same model on every definition of the share, the model's goalkeepers in and out."""
    rows = [variant_row(name, outfield, y, x) for name, y, x in VARIANTS]
    return pd.DataFrame(rows).rename(columns=MASTER_COLUMNS)


def within_role_slopes(outfield: pd.DataFrame, roles: str, out: Path) -> pd.DataFrame:
    """The load slope within each role (share ~ load + match) under every definition of the share
    as % of the pitch, with its forest plot."""
    rows = []
    for name, y, x in SAME_SCALE:
        for role in OUTFIELD:
            data = outfield[outfield["role"] == role].dropna(subset=[y, x])
            data = data.assign(load10=data[x] / 10)
            fit = ols(data, y, ["load10"], ["match"])
            rows.append({"variant": name, "role": role, "slope": fit.params["load10"], "se": fit.bse["load10"]})
    slopes = pd.DataFrame(rows)

    plots.forest(
        slopes,
        xlabel="change in pitch share (percentage points) per +10 load/min, within role, match dummies; 95 % intervals",
        title="Within-role slopes of share on load",
        path=out / "within_role_slopes.png",
        subtitle=f"Same {len(outfield)} outfield player-windows, "
        f"five definitions of pitch control; the {roles}'s roles.",
    )
    return slopes


def team_depth(base: dict[str, pd.DataFrame], model: dict[str, pd.DataFrame], out: Path) -> dict[str, pd.DataFrame]:
    """The baseline's team result (pitch advantage against relative load) with the territory of
    the model's tables (the home - away depth) added."""
    teams = team_table(base)
    home = teams[teams["side"] == "Home"][["match", "window", "relative_load", "pitch_advantage"]]
    model_teams = team_windows(model["per_minute"], WINDOW_MIN, BASELINE_STOPPAGE, roles=OUTFIELD)
    depth = model_teams.pivot_table(index=["match", "window"], columns="side", values="depth")
    depth["depth_diff"] = depth["Home"] - depth["Away"]  # > 0: the home team plays higher up
    pairs = home.merge(depth["depth_diff"].reset_index(), on=["match", "window"])

    models = []
    specifications = {
        "relative load only": ["relative_load"],
        "depth diff only": ["depth_diff"],
        "both": ["relative_load", "depth_diff"],
    }
    for name, numeric in specifications.items():
        fit = ols(pairs, "pitch_advantage", numeric)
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

    plots.scatter_panels(
        [
            (
                pairs["relative_load"],
                pairs["pitch_advantage"],
                "home − away load (per player-minute)",
                "home pitch advantage (pp): baseline",
            ),
            (
                pairs["depth_diff"],
                pairs["pitch_advantage"],
                "home − away depth (m, model)",
                "home pitch advantage (pp): baseline",
            ),
        ],
        title="The baseline's team-level result with territory added",
        path=out / "team_depth.png",
    )
    return {"team_window_with_depth": pairs, "team_depth_models": pd.DataFrame(models)}


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    args.out.mkdir(parents=True, exist_ok=True)
    found = matches(args)
    base = load_tables(found, BASELINE, args.data_folder, args.cache, args.overwrite)
    models = {}
    for gk in GOALKEEPERS:
        config = with_goalkeepers(MODEL, gk == "in")
        models[gk] = load_tables(found, config, args.data_folder, args.cache, args.overwrite)

    both = both_pipelines(base, models)
    outfield = both.assign(role=both[ROLE_COLUMNS[args.roles]])
    outfield = outfield[outfield["role"].isin(OUTFIELD)]

    results = {
        "player_window_both_pipelines": both,
        "pipeline_agreement": agreement(both, outfield, args.out),
        "comparison_master_table": master_table(outfield),
        "within_role_slopes": within_role_slopes(outfield, args.roles, args.out),
    }
    results |= team_depth(base, models["in"], args.out)

    save(results, args.out, PRINTED)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
