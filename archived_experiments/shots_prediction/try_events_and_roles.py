"""Try two additions to shot_prediction/event_model.py's features at the notebook's cutoffs, each refitted out of
match like compare.py's variant B (the model fitted on event_model's own features):
1. recent events: whether a corner, or a shot, happened in the last few seconds before the cutoff, as far as the
   input's events show it by then;
2. the carrier's role guessed from the tracking, where event_model now always says "Unknown".

Needs the notebook re-run and the spec-format halves of build_inputs.py and build_events.py. Writes its tables to
experiments/shot_comparison/. Run from the repository root:
    PYTHONPATH=. python3 -W ignore archived_experiments/shots_prediction/try_events_and_roles.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from archived_experiments.shots_prediction.compare import (
    CATEGORICAL,
    FIRST_FRAME,
    FRAME_FIELDS,
    HERE,
    INPUTS,
    NUMERIC,
    SEED,
    notebook_table,
    scores,
)
from shot_prediction.event_model import goalkeeper, home_attacks_right, inside_pitch, shot_features

EVENT_FIELDS = ("event_time", "event_available_time", "event_type")
EVENT_TYPES = {"corner": "CornerKick", "shot": "ShotAtGoal"}
RECENT_WINDOWS_S = (5, 10, 20)
MAIN_WINDOW_S = 10
CARRIER_MAX_DISTANCE_M = 2.5  # the notebook's MAX_CARRIER_DISTANCE_M
DEFENDERS, FORWARDS = 4, 1  # the most common lineup of our matches' starters: 4 defenders, 5 midfielders, 1 forward
ROLES = ["Goalkeeper", "Defender", "Midfielder", "Forward"]


def recent_event(tracking: dict, event_type: str, window_s: float) -> float:
    """1.0 if an event of `event_type` happened in the `window_s` seconds up to the cutoff and was available by the
    cutoff, else 0.0."""
    cutoff = tracking["cutoff_time"]
    happened = tracking["event_time"]
    recent = (tracking["event_type"] == event_type) & (happened > cutoff - window_s) & (happened <= cutoff)
    recent &= tracking["event_available_time"] <= cutoff
    return float(recent.any())


def advance(positions: np.ndarray, players: np.ndarray, defends_left: bool) -> np.ndarray:
    """(players,) how far toward the goal attacked each of the given players stood on average over the history,
    measured from the team's mean x at each frame, so that the whole team moving does not change it.

    positions: (frames, all players, 2) a team's positions; players: the columns to measure, each with a position at
    the cutoff.
    """
    x = positions[..., 0]
    tracked = np.isfinite(x)
    team_mean_x = np.where(tracked, x, 0).sum(axis=1) / np.maximum(tracked.sum(axis=1), 1)
    mean_offset = np.nanmean(x[:, players] - team_mean_x[:, None], axis=0)
    return mean_offset if defends_left else -mean_offset


def carrier_role(tracking: dict, side: str, home_right: bool | None) -> str:
    """The role of the carrier, the possessing team's player nearest the ball within CARRIER_MAX_DISTANCE_M while the
    ball is in play, guessed from the tracking: the goalkeeper as event_model finds it, then, ranking the other players
    on the pitch by advance, the DEFENDERS deepest are defenders, the FORWARDS most advanced forwards and the rest
    midfielders. "Unknown" when there is no such carrier, as in the notebook."""
    ball = tracking["ball"][-1]
    if side == "Unknown" or home_right is None or not tracking["active"][-1] or not np.isfinite(ball).all():
        return "Unknown"
    positions = tracking[side]
    on_pitch = np.flatnonzero(inside_pitch(positions[-1]))
    if not len(on_pitch):
        return "Unknown"
    distances = np.linalg.norm(positions[-1, on_pitch] - ball, axis=1)
    if distances.min() > CARRIER_MAX_DISTANCE_M:
        return "Unknown"
    carrier = on_pitch[np.argmin(distances)]
    defends_left = home_right == (side == "home")
    keeper = goalkeeper(positions, defends_left)
    if carrier == keeper:
        return "Goalkeeper"
    outfield = on_pitch[on_pitch != keeper]
    advanced = advance(positions, outfield, defends_left)
    players_deeper = int((advanced < advanced[outfield == carrier][0]).sum())
    if players_deeper < DEFENDERS:
        return "Defender"
    if players_deeper >= len(outfield) - FORWARDS:
        return "Forward"
    return "Midfielder"


def feature_table(cutoffs: pd.DataFrame) -> pd.DataFrame:
    """event_model's features at every cutoff (match_id, half, frame) of the notebook, with the carrier's role from
    the tracking (tracking_role) and, for each window, whether a corner or a shot came just before (corner_last_10s,
    ...)."""
    rows = []
    for (match, half), part in cutoffs.groupby(["match_id", "half"], sort=False):
        with np.load(INPUTS / f"{match}_{half}.npz", allow_pickle=False) as stored:
            frame_fields = {name: stored[name] for name in FRAME_FIELDS}
        with np.load(INPUTS / f"{match}_{half}_events.npz", allow_pickle=False) as stored:
            event_fields = {name: stored[name] for name in EVENT_FIELDS}
        for row_id, frame in zip(part.index, part["frame"]):
            end = int(frame) - FIRST_FRAME[half] + 1
            tracking = {name: values[:end] for name, values in frame_fields.items()}
            tracking["cutoff_time"] = float(frame_fields["time"][end - 1])
            tracking.update(event_fields)  # every event of the half: recent_event keeps those known by the cutoff
            features = shot_features(tracking)
            home_right = home_attacks_right(tracking["home"], tracking["away"])
            recent = {
                f"{name}_last_{window_s}s": recent_event(tracking, event_type, window_s)
                for name, event_type in EVENT_TYPES.items()
                for window_s in RECENT_WINDOWS_S
            }
            role = carrier_role(tracking, features["possessing_side"], home_right)
            rows.append({"row_id": row_id, **features, "tracking_role": role, **recent})
    table = pd.DataFrame(rows).set_index("row_id").loc[cutoffs.index]
    for column in CATEGORICAL:
        table[column] = table[column].astype(str)
    return table


def with_tracking_roles(table: pd.DataFrame) -> pd.DataFrame:
    """`table` with the notebook's two role features taken from tracking_role."""
    table = table.copy()
    table["possessor_role"] = table["tracking_role"]
    table["role_proxy_available"] = (table["tracking_role"] != "Unknown").astype(float)
    return table


def make_pipeline(numeric: list[str], categorical: list[str]) -> Pipeline:
    """compare.py's make_pipeline (the notebook's) for the given feature columns."""
    prep = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    classifier = LogisticRegression(C=1.0, max_iter=3000, solver="liblinear", random_state=SEED)
    return Pipeline([("preprocess", prep), ("classifier", classifier)])


def out_of_match(table: pd.DataFrame, numeric: list[str], labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Probabilities for every row from a model fitted on the other five matches, as compare.py's out_of_match."""
    probabilities = np.empty(len(labels))
    columns = numeric + CATEGORICAL
    for fit_rows, held_out in GroupKFold(n_splits=len(np.unique(groups))).split(table, labels, groups):
        model = make_pipeline(numeric, CATEGORICAL).fit(table.iloc[fit_rows][columns], labels[fit_rows])
        probabilities[held_out] = model.predict_proba(table.iloc[held_out][columns])[:, 1]
    return np.clip(probabilities, 1e-7, 1 - 1e-7)


def event_columns(window_s: int) -> list[str]:
    """The recent-event features for one window."""
    return [f"{name}_last_{window_s}s" for name in EVENT_TYPES]


if __name__ == "__main__":
    notebook = notebook_table()
    labels = notebook["shot_next_30s"].to_numpy(int)
    groups = notebook["match_id"].to_numpy()
    table = feature_table(notebook)
    roles_table = with_tracking_roles(table)

    print("Carrier's role, notebook (position codes) vs tracking, where the notebook knows it:")
    known = notebook["role_proxy_available"].to_numpy(float) == 1
    print(pd.crosstab(notebook.loc[known, "possessor_role"], table.loc[known, "tracking_role"]).to_string())
    print(f"agreement: {(notebook.loc[known, 'possessor_role'] == table.loc[known, 'tracking_role']).mean():.3f}")
    print("Tracking roles over all cutoffs:", table["tracking_role"].value_counts().to_dict(), "\n")

    main_events = event_columns(MAIN_WINDOW_S)
    variants = {
        "B: event_model features (now)": (table, NUMERIC),
        f"+ events ({MAIN_WINDOW_S} s)": (table, NUMERIC + main_events),
        "+ tracking roles": (roles_table, NUMERIC),
        f"+ both ({MAIN_WINDOW_S} s)": (roles_table, NUMERIC + main_events),
        **{
            f"+ events ({window_s} s)": (table, NUMERIC + event_columns(window_s))
            for window_s in RECENT_WINDOWS_S
            if window_s != MAIN_WINDOW_S
        },
    }
    predictions = {name: out_of_match(data, numeric, labels, groups) for name, (data, numeric) in variants.items()}
    results = pd.DataFrame([{"model": name, **scores(labels, p)} for name, p in predictions.items()])
    results.to_csv(HERE / "try_events_and_roles_scores.csv", index=False)
    print(f"Out of match: {len(labels)} cutoffs, {labels.sum()} followed by a shot")
    print(results.round(5).to_string(index=False), "\n")

    by_match = pd.DataFrame({"match": groups, "label": labels})
    baseline = list(variants)[0]
    per_match = pd.DataFrame(
        {
            name: by_match.assign(p=p)
            .groupby("match")
            .apply(lambda g: brier_score_loss(g["label"], g["p"]), include_groups=False)
            for name, p in predictions.items()
        }
    )
    per_match.to_csv(HERE / "try_events_and_roles_per_match_brier.csv")
    print("Brier by held-out match, change from B (negative is better):")
    print(per_match.iloc[:, 1:4].sub(per_match[baseline], axis=0).round(5).to_string(), "\n")

    print("Cutoffs just after an event: shot rate and mean out-of-match probability")
    for column in main_events:
        rows = table[column].to_numpy() == 1
        means = {name: round(float(predictions[name][rows].mean()), 3) for name in list(variants)[:4]}
        print(f"{column}: {rows.sum()} cutoffs, shot rate {labels[rows].mean():.3f}, mean p {means}")

    both_numeric = NUMERIC + main_events
    full_fit = make_pipeline(both_numeric, CATEGORICAL).fit(roles_table[both_numeric + CATEGORICAL], labels)
    coefficients = pd.Series(
        full_fit[-1].coef_[0], index=full_fit[:-1].get_feature_names_out(), name="coefficient (fit on all six)"
    )
    new_terms = coefficients[coefficients.index.str.contains(f"last_{MAIN_WINDOW_S}s|role")]
    print("\nCoefficients of the new terms (numeric ones per standard deviation):")
    print(new_terms.round(3).to_string())
