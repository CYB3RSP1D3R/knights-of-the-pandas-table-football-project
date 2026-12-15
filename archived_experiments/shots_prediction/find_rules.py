"""Look for situations where a shot (option 1) or a foul (option 2) follows within 30 s more often than not: only
there does a "yes" decision earn points (+3 if right, -1 if wrong, against "no" earning +3 when nothing follows).
Rules are shallow decision trees whose leaves with a training rate above 0.5 say "yes", tested out of match.

Needs experiments/shot_comparison (the notebook re-run, and the outputs of build_inputs.py and build_events.py). Run from the repository
root:
    PYTHONPATH=. python3 -W ignore archived_experiments/shots_prediction/find_rules.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from archived_experiments.shots_prediction.compare import FIRST_FRAME, FRAME_FIELDS, INPUTS, notebook_table
from archived_experiments.shots_prediction.try_events_and_roles import ROLES, carrier_role, recent_event
from shot_prediction.event_model import HALF_LENGTH_M, POSSESSING_SIDE, home_attacks_right, inside_pitch, shot_features

OUT = Path("experiments") / "shot_rules"
PUBLIC_DATA = Path("..") / "public_data"
EVENT_FIELDS = ("event_time", "event_available_time", "event_type")
FORECAST_S = 30
TARGETS = {"shot": "ShotAtGoal", "foul": "Foul"}
RECENT = {
    "corner_last_10s": ("CornerKick", 10),
    "shot_last_10s": ("ShotAtGoal", 10),
    "tackle_last_10s": ("TacklingGame", 10),
    "free_kick_last_10s": ("FreeKick", 10),
    "foul_last_30s": ("Foul", 30),
}
TREE_FEATURES = [
    "ball_goal_distance_m",
    "attack_progress_m",
    "abs_ball_y_m",
    "progress_last_5s_m",
    "lateral_last_5s_m",
    "carrier_distance_m",
    "own_pitch_share_t",
    "own_attacking_third_share_t",
    "contested_share_t",
    "match_minute_proxy",
    "goal_side_opponents",
    "nearest_opponent_m",
    *RECENT,
    *(f"carrier_is_{role.lower()}" for role in ROLES),
]
CONFIGS = [(depth, leaf) for depth in (2, 3, 4) for leaf in (20, 40, 80)]  # tree depth, smallest leaf
GAIN_PER_HIT, LOSS_PER_MISS = 4, 4  # a "yes" changes a window's points from -1 to +3, or from +3 to -1


def follows(events: dict, event_type: str, cutoff_time: float) -> int:
    """1 if an event of `event_type` happens in (cutoff, cutoff + FORECAST_S], the task's forecast interval."""
    times = events["event_time"][events["event_type"] == event_type]
    return int(((times > cutoff_time) & (times <= cutoff_time + FORECAST_S)).any())


def opponents_view(tracking: dict, side: str) -> tuple[np.ndarray, np.ndarray, bool | None]:
    """The ball at the cutoff, the opponents of `side` on the pitch, and whether `side` attacks toward +x."""
    home_right = home_attacks_right(tracking["home"], tracking["away"])
    attacking_right = None if home_right is None else home_right == (side == "home")
    opponents = tracking["away" if side == "home" else "home"][-1]
    return tracking["ball"][-1], opponents[inside_pitch(opponents)], attacking_right


def goal_side_opponents(tracking: dict, side: str) -> float:
    """How many opponents of the team in possession are nearer the goal it attacks than the ball is."""
    if side == "Unknown":
        return np.nan
    ball, opponents, attacking_right = opponents_view(tracking, side)
    if attacking_right is None or not np.isfinite(ball).all():
        return np.nan
    goal = np.array([HALF_LENGTH_M if attacking_right else -HALF_LENGTH_M, 0.0])
    nearer = np.linalg.norm(opponents - goal, axis=1) < np.linalg.norm(ball - goal)
    return float(nearer.sum())


def nearest_opponent(tracking: dict, side: str) -> float:
    """Metres from the ball to the nearest opponent of the team in possession."""
    if side == "Unknown":
        return np.nan
    ball, opponents, _ = opponents_view(tracking, side)
    if not len(opponents) or not np.isfinite(ball).all():
        return np.nan
    return float(np.linalg.norm(opponents - ball, axis=1).min())


def cutoff_row(tracking: dict, events: dict) -> dict:
    """Every feature the rules may use at the cutoff, the last frame of `tracking`, and what follows it."""
    features = shot_features(tracking)
    side = POSSESSING_SIDE.get(int(tracking["possession"][-1]), "Unknown")
    home_right = home_attacks_right(tracking["home"], tracking["away"])
    role = carrier_role(tracking, side, home_right)
    return {
        **features,
        "goal_side_opponents": goal_side_opponents(tracking, side),
        "nearest_opponent_m": nearest_opponent(tracking, side),
        **{name: recent_event(tracking, kind, window_s) for name, (kind, window_s) in RECENT.items()},
        **{f"carrier_is_{known.lower()}": float(role == known) for known in ROLES},
        **{f"{target}_next_30s": follows(events, kind, tracking["cutoff_time"]) for target, kind in TARGETS.items()},
    }


def build_table(cutoffs: pd.DataFrame) -> pd.DataFrame:
    """cutoff_row at every cutoff (match_id, half, frame) of the notebook, from the spec-format halves."""
    rows = []
    for (match, half), part in cutoffs.groupby(["match_id", "half"], sort=False):
        with np.load(INPUTS / f"{match}_{half}.npz", allow_pickle=False) as stored:
            frame_fields = {name: stored[name] for name in FRAME_FIELDS}
        with np.load(INPUTS / f"{match}_{half}_events.npz", allow_pickle=False) as stored:
            events = {name: stored[name] for name in EVENT_FIELDS}
        for row_id, frame in zip(part.index, part["frame"]):
            end = int(frame) - FIRST_FRAME[half] + 1
            tracking = {name: values[:end] for name, values in frame_fields.items()}
            tracking["cutoff_time"] = float(frame_fields["time"][end - 1])
            tracking.update(events)  # recent_event keeps only those available by the cutoff
            rows.append({"row_id": row_id, **cutoff_row(tracking, events)})
    return pd.DataFrame(rows).set_index("row_id").loc[cutoffs.index]


def public_label_check() -> pd.DataFrame:
    """follows() at the public match's task-3 cutoffs against the course's targets, per target."""
    manifest = json.loads((PUBLIC_DATA / "manifest.json").read_text())
    ours, reference = [], []
    for half in FIRST_FRAME:
        with np.load(PUBLIC_DATA / f"{half}.npz", allow_pickle=False) as stored:
            events = {name: stored[name] for name in EVENT_FIELDS}
            times = stored["time"]
        with np.load(PUBLIC_DATA / "reference" / f"task3_{half}.npz", allow_pickle=False) as stored:
            target_by_window = dict(zip(stored["sample_ids"], stored["target"]))
        for window in manifest["windows"]["task3"]:
            if window["half"] == half:
                cutoff_time = float(times[window["cutoff_index"]])
                ours.append([follows(events, kind, cutoff_time) for kind in TARGETS.values()])
                reference.append(target_by_window[window["id"]])
    ours, reference = np.array(ours), np.array(reference)
    return pd.DataFrame(
        {"windows": len(ours), "positive": reference.sum(axis=0), "agree": (ours == reference).sum(axis=0)},
        index=list(TARGETS),
    )


def yes_leaves(tree: DecisionTreeClassifier, features: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """The tree's leaves whose training rate is above 0.5, where "yes" is expected to earn points."""
    leaves = tree.apply(features)
    rates = pd.Series(labels).groupby(leaves).mean()
    return rates.index[rates > 0.5].to_numpy()


def rule_calls(train: pd.DataFrame, train_labels: np.ndarray, test: pd.DataFrame, depth: int, leaf: int):
    """(test rows,) whether the rule fitted on `train` says "yes", and the fitted tree."""
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0).fit(train, train_labels)
    return np.isin(tree.apply(test), yes_leaves(tree, train, train_labels)), tree


def points_gain(calls: np.ndarray, labels: np.ndarray) -> int:
    """Points gained over always answering "no"."""
    return int(GAIN_PER_HIT * (labels[calls] == 1).sum() - LOSS_PER_MISS * (labels[calls] == 0).sum())


def out_of_match(features: pd.DataFrame, labels: np.ndarray, groups: np.ndarray, depth: int, leaf: int):
    """(rows,) the "yes" calls of rules fitted on the other matches."""
    calls = np.zeros(len(labels), dtype=bool)
    for fit_rows, held_out in GroupKFold(n_splits=len(np.unique(groups))).split(features, labels, groups):
        calls[held_out], _ = rule_calls(features.iloc[fit_rows], labels[fit_rows], features.iloc[held_out], depth, leaf)
    return calls


def nested_out_of_match(features: pd.DataFrame, labels: np.ndarray, groups: np.ndarray):
    """(rows,) the "yes" calls when each held-out match's rule also has its settings chosen on the other matches
    only (by their own out-of-match points), and the settings chosen per held-out match."""
    calls, chosen = np.zeros(len(labels), dtype=bool), {}
    for fit_rows, held_out in GroupKFold(n_splits=len(np.unique(groups))).split(features, labels, groups):
        train, train_labels, train_groups = features.iloc[fit_rows], labels[fit_rows], groups[fit_rows]
        inner = {
            config: points_gain(out_of_match(train, train_labels, train_groups, *config), train_labels)
            for config in CONFIGS
        }
        best = max(CONFIGS, key=lambda config: (inner[config], config[1], -config[0]))  # ties: the simpler rule
        chosen[groups[held_out][0]] = (best, inner[best])
        calls[held_out], _ = rule_calls(train, train_labels, features.iloc[held_out], *best)
    return calls, chosen


def report(target: str, table: pd.DataFrame, groups: np.ndarray) -> None:
    """Print the search for one target: base rate, best in-sample leaves, out-of-match points per setting and with
    the setting chosen inside each fold, and the rule of the best setting fitted on all six matches."""
    labels = table[f"{target}_next_30s"].to_numpy(int)
    features = table[TREE_FEATURES]
    print(f"\n===== {target.upper()}: {labels.sum()} of {len(labels)} cutoffs followed ({labels.mean():.1%}) =====")
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0).fit(features, labels)
    leaf_rates = pd.Series(labels).groupby(tree.apply(features)).agg(["size", "mean"]).sort_values("mean")
    print(
        "In-sample, depth 4, leaves of 20+: (size, rate) of the three best", leaf_rates.tail(3).round(3).values.tolist()
    )

    rows = []
    for depth, leaf in CONFIGS:
        calls = out_of_match(features, labels, groups, depth, leaf)
        rows.append(
            {
                "depth": depth,
                "min leaf": leaf,
                "calls": int(calls.sum()),
                "right": int(labels[calls].sum()),
                "gain": points_gain(calls, labels),
            }
        )
    settings = pd.DataFrame(rows)
    print("Out of match, per setting (picking the best one here would be optimistic):")
    print(settings.to_string(index=False))

    calls, chosen = nested_out_of_match(features, labels, groups)
    print(
        f"Out of match, setting chosen inside each fold: {int(calls.sum())} calls, "
        f"{int(labels[calls].sum())} right, gain {points_gain(calls, labels):+d} points"
    )
    window_gain = np.where(calls, np.where(labels == 1, GAIN_PER_HIT, -LOSS_PER_MISS), 0)
    per_match = pd.DataFrame(
        {
            "setting (depth, leaf)": {match: setting for match, (setting, _) in chosen.items()},
            "calls": pd.Series(calls).groupby(groups).sum(),
            "gain": pd.Series(window_gain).groupby(groups).sum(),
        }
    )
    print(per_match.to_string())

    best = settings.sort_values(["gain", "min leaf", "depth"], ascending=[False, False, True]).iloc[0]
    best_depth, best_leaf = int(best["depth"]), int(best["min leaf"])
    calls_all, tree_all = rule_calls(features, labels, features, best_depth, best_leaf)
    print(
        f"Rule of the best setting (depth {best_depth}, leaf {best_leaf}) fitted on all six: {int(calls_all.sum())} calls"
    )
    print(export_text(tree_all, feature_names=TREE_FEATURES, show_weights=True, decimals=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("Labels at the public task-3 windows against the course's targets:")
    print(public_label_check().to_string())

    notebook = notebook_table()
    cache = OUT / "features.csv"
    if cache.is_file():
        table = pd.read_csv(cache, index_col=0)
    else:
        table = build_table(notebook)
        table.to_csv(cache)
    agree = (table["shot_next_30s"].to_numpy() == notebook["shot_next_30s"].to_numpy()).mean()
    print(f"Shot labels equal to the notebook's at {agree:.1%} of {len(table)} cutoffs")

    groups = notebook["match_id"].to_numpy()
    for target in TARGETS:
        report(target, table, groups)
