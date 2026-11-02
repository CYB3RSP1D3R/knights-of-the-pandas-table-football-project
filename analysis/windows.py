"""Time windows over the tables of pipelines.match_tables: per player, per team, and per team from the snapshots.

Windows run on the match clock (the second half starts at minute 45), so a window can span half-time, e.g. 30–60.
Stoppage time needs a rule per half, because its minutes carry the numbers of the next half's first minutes:
"separate" gives it its own window ("45+", "90+"), "fold" adds it to the half's last regular window, and "exclude"
drops it. The baseline excludes first-half stoppage time and keeps the second half's apart, as published.
"""
import numpy as np
import pandas as pd

from preprocessing.match_state import PERIODS

STOPPAGE_POLICIES = ("separate", "fold", "exclude")
BASELINE_STOPPAGE = {"firstHalf": "exclude", "secondHalf": "separate"}
PLAYER_KEYS = ["match", "side", "team", "xID", "pID", "player", "position", "role"]
WINDOW_KEYS = ["window", "window_start", "window_stoppage"]


def add_windows(table: pd.DataFrame, length: int, stoppage: dict[str, str] | None = None) -> pd.DataFrame:
    """Copy of `table` (columns half, minute, stoppage) with every row's window: its label
    ("0–30", or "45+" / "90+" for stoppage time kept apart), its first minute (window_start) and
    whether it is stoppage time (window_stoppage). Rows of excluded stoppage time are left out.
    `stoppage` maps a half to a policy; halves not listed keep their stoppage time apart."""
    stoppage = {} if stoppage is None else stoppage
    policy = table["half"].map(lambda half: stoppage.get(half, "separate"))
    if not set(policy) <= set(STOPPAGE_POLICIES):
        raise ValueError(f"stoppage policies must be among {STOPPAGE_POLICIES}, got {sorted(set(policy))}")

    end = table["half"].map(lambda half: sum(PERIODS[half]))  # the minute regular time ends
    in_stoppage = table["stoppage"]
    minute = np.where(in_stoppage & (policy == "fold"), end - 1, table["minute"])
    start = minute // length * length
    apart = (in_stoppage & (policy == "separate")).to_numpy()

    windowed = table.copy()
    windowed["window_start"] = np.where(apart, end, start)
    windowed["window_stoppage"] = apart
    labels = [f"{first}–{first + length}" for first in start]
    windowed["window"] = np.where(apart, end.astype(str) + "+", labels)
    return windowed[~(in_stoppage & (policy == "exclude")).to_numpy()]


def _state(score_diff: pd.Series) -> np.ndarray:
    """The score state: winning above +0.5 goals on average, losing below -0.5, else level."""
    return np.select([score_diff > 0.5, score_diff < -0.5], ["winning", "losing"], "level")


def player_windows(
    per_minute: pd.DataFrame,
    length: int,
    stoppage: dict[str, str] | None = None,
    areas: tuple[str, ...] = (),
) -> pd.DataFrame:
    """One row per player and window: load, distance, kinematic frames and minutes on the pitch summed; depth and score
    difference averaged over the frames tracked; for every variant of `areas` the player's mean area over its snapshots
    (area_<v>), their number, the share of the pitch in % (share_pct_<v>) and the player's mean share of the team's area
    in them (share_in_team_<v>, which substitutes do not dilute); load and distance per minute; and the score state."""
    minutes = add_windows(per_minute, length, stoppage)
    minutes = minutes.assign(
        depth_sum=minutes["depth"] * minutes["present"],
        score_sum=minutes["score_diff"] * minutes["present"],
    )
    sums = ["load", "distance", "frames", "minutes_on_pitch", "present", "depth_sum", "score_sum"]
    for variant in areas:
        snapshots = minutes[f"snapshots_{variant}"]
        area, team_share = minutes[f"area_{variant}"], minutes[f"team_share_{variant}"]
        minutes[f"area_{variant}_sum"] = area.fillna(0) * snapshots
        minutes[f"team_share_{variant}_sum"] = team_share.fillna(0) * snapshots
        sums += [f"area_{variant}_sum", f"team_share_{variant}_sum", f"snapshots_{variant}"]

    windows = minutes.groupby(PLAYER_KEYS + WINDOW_KEYS, dropna=False, sort=True).agg(
        **{column: (column, "sum") for column in sums}, pitch_area=("pitch_area", "first")
    )
    windows = windows.reset_index()
    windows["depth"] = windows.pop("depth_sum") / windows["present"]
    windows["score_diff"] = windows.pop("score_sum") / windows["present"]
    on_pitch = windows["minutes_on_pitch"].where(windows["minutes_on_pitch"] > 0)
    windows["load_per_min"] = windows["load"] / on_pitch
    windows["dist_per_min"] = windows["distance"] / on_pitch
    for variant in areas:
        snapshots = windows[f"snapshots_{variant}"].where(windows[f"snapshots_{variant}"] > 0)
        windows[f"area_{variant}"] = windows.pop(f"area_{variant}_sum") / snapshots
        windows[f"share_pct_{variant}"] = 100 * windows[f"area_{variant}"] / windows["pitch_area"]
        windows[f"share_in_team_{variant}"] = windows.pop(f"team_share_{variant}_sum") / snapshots
    windows["state"] = _state(windows["score_diff"])
    return windows


def team_windows(
    per_minute: pd.DataFrame,
    length: int,
    stoppage: dict[str, str] | None = None,
    roles: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """One row per team and window, over the players of `roles` (all if None): load and minutes on
    the pitch summed, load per player-minute, depth and score difference averaged over tracked
    frames, the score state, and the load per player-minute of every role (load_<role>)."""
    minutes = add_windows(per_minute, length, stoppage)
    if roles is not None:
        minutes = minutes[minutes["role"].isin(roles)]
    minutes = minutes.assign(
        depth_sum=minutes["depth"] * minutes["present"],
        score_sum=minutes["score_diff"] * minutes["present"],
    )

    keys = ["match", "side", "team"] + WINDOW_KEYS
    windows = minutes.groupby(keys).agg(
        load=("load", "sum"),
        minutes_on_pitch=("minutes_on_pitch", "sum"),
        present=("present", "sum"),
        depth_sum=("depth_sum", "sum"),
        score_sum=("score_sum", "sum"),
        players=("pID", "nunique"),
    )
    windows = windows.reset_index()
    windows["load_per_player_min"] = windows["load"] / windows["minutes_on_pitch"]
    windows["depth"] = windows.pop("depth_sum") / windows["present"]
    windows["score_diff"] = windows.pop("score_sum") / windows["present"]
    windows["state"] = _state(windows["score_diff"])

    by_role = minutes.groupby(keys + ["role"])[["load", "minutes_on_pitch"]].sum()
    by_role = (by_role["load"] / by_role["minutes_on_pitch"]).unstack("role")
    by_role.columns = [f"load_{role}" for role in by_role.columns]
    return windows.merge(by_role.reset_index(), on=keys, how="left")


def team_shares(
    snapshots: pd.DataFrame, variant: str, length: int, stoppage: dict[str, str] | None = None
) -> pd.DataFrame:
    """One row per team and window from the snapshots of `variant`: the team's mean share of the
    pitch (share), its number of snapshots and, for the arrival-time variants, the split control's
    share (split_share), the contested share and the team's control of its attacking third (att3);
    the home control of the zones stays in the home team's view."""
    windowed = add_windows(snapshots[snapshots["variant"] == variant], length, stoppage)
    candidates = ["home_share", "split_share", "contested", "home_att3", "away_att3"]
    candidates += [column for column in windowed.columns if column.startswith("zone_")]
    # the variant's own measures: the others are missing from its rows
    measures = [c for c in candidates if c in windowed and windowed[c].notna().any()]

    groups = windowed.groupby(["match"] + WINDOW_KEYS)
    means = groups[measures].mean()
    means["snapshots"] = groups.size()
    means = means.reset_index()

    teams = []
    for side in ("Home", "Away"):
        team = means.copy()
        team.insert(1, "side", side)
        home = side == "Home"
        team["share"] = team["home_share"] if home else 1 - team["home_share"]
        if "split_share" in team:
            team["split_share"] = team["split_share"] if home else 1 - team["split_share"]
            team["att3"] = team["home_att3"] if home else team["away_att3"]
        teams.append(team)
    return pd.concat(teams, ignore_index=True).drop(columns="home_share")
