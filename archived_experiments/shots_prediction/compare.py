"""Compare shot_prediction/event_model.py with Team_Tech2_Shots_Final_Handoff.ipynb at the notebook's own cutoffs.

Needs the notebook re-run (its feature table in experiments/shot_comparison/tt2_shot_prediction/) and the spec-format
halves of build_inputs.py. Writes its tables to experiments/shot_comparison/. Run from the repository root:
    PYTHONPATH=. python3 archived_experiments/shots_prediction/compare.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from shot_prediction.event_model import EventModel, shot_features

HERE = Path("experiments") / "shot_comparison"
NOTEBOOK_OUT = HERE / "tt2_shot_prediction"
INPUTS = HERE / "inputs"
FIRST_FRAME = {"firstHalf": 10000, "secondHalf": 100000}
FRAME_FIELDS = ("home", "away", "ball", "possession", "active", "time", "frame")
NUMERIC = [
    "ball_goal_distance_m",
    "attack_progress_m",
    "abs_ball_y_m",
    "ball_z",
    "progress_last_5s_m",
    "lateral_last_5s_m",
    "match_minute_proxy",
    "carrier_distance_m",
    "role_proxy_available",
    "own_pitch_share_t",
    "own_attacking_third_share_t",
    "contested_share_t",
]
CATEGORICAL = ["possessing_side", "half", "possessor_role"]
ROLE_COLUMNS = ["possessor_role", "role_proxy_available"]
SEED = 2098
CORRECT, WRONG = 3, -1


def notebook_table() -> pd.DataFrame:
    """The notebook's cutoffs and features, typed as its modelling cells type them."""
    table = pd.read_csv(NOTEBOOK_OUT / "shot_windows_stage4_features.csv")
    for column in NUMERIC:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    for column in CATEGORICAL:
        table[column] = table[column].fillna("Unknown").astype(str)
    return table


def adapter_table(cutoffs: pd.DataFrame) -> pd.DataFrame:
    """event_model's features at every cutoff (match_id, half, frame) of the notebook, from the spec-format halves."""
    rows = []
    for (match, half), part in cutoffs.groupby(["match_id", "half"], sort=False):
        with np.load(INPUTS / f"{match}_{half}.npz", allow_pickle=False) as stored:
            fields = {name: stored[name] for name in FRAME_FIELDS}
        for row_id, frame in zip(part.index, part["frame"]):
            end = int(frame) - FIRST_FRAME[half] + 1
            tracking = {name: values[:end] for name, values in fields.items()}
            tracking["cutoff_time"] = float(fields["time"][end - 1])
            rows.append({"row_id": row_id, **shot_features(tracking)})
    adapter = pd.DataFrame(rows).set_index("row_id").loc[cutoffs.index]
    for column in CATEGORICAL:
        adapter[column] = adapter[column].astype(str)
    return adapter


def feature_agreement(notebook: pd.DataFrame, adapter: pd.DataFrame) -> pd.DataFrame:
    """Per feature: how often each side is missing, and on rows where both have it, the mean absolute difference,
    the correlation and the share of rows that agree (within 1e-6, or equal categories)."""
    rows = []
    for column in NUMERIC:
        a, b = notebook[column].to_numpy(float), adapter[column].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        rows.append(
            {
                "feature": column,
                "missing_notebook": int((~np.isfinite(a)).sum()),
                "missing_event_model": int((~np.isfinite(b)).sum()),
                "rows_compared": int(both.sum()),
                "mean_abs_diff": np.abs(a[both] - b[both]).mean() if both.any() else np.nan,
                "correlation": np.corrcoef(a[both], b[both])[0, 1] if both.sum() > 2 and b[both].std() > 0 else np.nan,
                "share_equal": np.mean(np.abs(a[both] - b[both]) < 1e-6) if both.any() else np.nan,
            }
        )
    for column in CATEGORICAL:
        rows.append(
            {
                "feature": column,
                "rows_compared": len(notebook),
                "share_equal": float((notebook[column].to_numpy() == adapter[column].to_numpy()).mean()),
            }
        )
    return pd.DataFrame(rows)


def make_pipeline() -> Pipeline:
    """The notebook's make_pipeline, unchanged."""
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
                NUMERIC,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    classifier = LogisticRegression(C=1.0, max_iter=3000, solver="liblinear", random_state=SEED)
    return Pipeline([("preprocess", prep), ("classifier", classifier)])


def out_of_match(train: pd.DataFrame, test: pd.DataFrame, labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Probabilities for every row from a model fitted on the other five matches' `train` rows and applied to the
    held-out match's `test` rows, as the notebook's GroupKFold does."""
    probabilities = np.empty(len(labels))
    for fit_rows, held_out in GroupKFold(n_splits=len(np.unique(groups))).split(train, labels, groups):
        model = make_pipeline().fit(train.iloc[fit_rows][NUMERIC + CATEGORICAL], labels[fit_rows])
        probabilities[held_out] = model.predict_proba(test.iloc[held_out][NUMERIC + CATEGORICAL])[:, 1]
    return np.clip(probabilities, 1e-7, 1 - 1e-7)


def scores(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """The notebook's probability metrics and the points of its 0.5 decision rule."""
    calls = probabilities >= 0.5
    points = np.where(calls == labels.astype(bool), CORRECT, WRONG)
    return {
        "Brier": brier_score_loss(labels, probabilities),
        "AP": average_precision_score(labels, probabilities),
        "ROC_AUC": roc_auc_score(labels, probabilities),
        "shot_calls": int(calls.sum()),
        "points": int(points.sum()),
    }


if __name__ == "__main__":
    notebook = notebook_table()
    labels = notebook["shot_next_30s"].to_numpy(int)
    groups = notebook["match_id"].to_numpy()
    adapter = adapter_table(notebook)

    agreement = feature_agreement(notebook, adapter)
    agreement.to_csv(HERE / "feature_agreement.csv", index=False)
    print(agreement.round(4).to_string(index=False), "\n")

    with_roles = adapter.copy()
    with_roles[ROLE_COLUMNS] = notebook[ROLE_COLUMNS]
    shipped = EventModel("shot_prediction")
    in_sample = {
        "notebook features": [shipped.shot_probability(row) for row in notebook.to_dict("records")],
        "event_model features": [shipped.shot_probability(row) for row in adapter.to_dict("records")],
    }
    variants = {
        "Historical frequency": None,
        "A: notebook (train and test on its features)": (notebook, notebook),
        "C: event_model as shipped (train notebook, test event_model)": (notebook, adapter),
        "C + the notebook's carrier roles": (notebook, with_roles),
        "B: retrained on event_model's features": (adapter, adapter),
    }
    results, predictions = [], {}
    for name, tables in variants.items():
        if tables is None:
            probabilities = np.empty(len(labels))
            for fit_rows, held_out in GroupKFold(n_splits=6).split(notebook, labels, groups):
                probabilities[held_out] = labels[fit_rows].mean()
        else:
            train, test = tables
            probabilities = out_of_match(train, test, labels, groups)
        predictions[name] = probabilities
        results.append({"model": name, **scores(labels, probabilities)})
    results.append({"model": "Always 'no shot'", "shot_calls": 0, "points": int(np.where(labels == 0, 3, -1).sum())})
    results = pd.DataFrame(results)
    results.to_csv(HERE / "out_of_match_scores.csv", index=False)
    print(f"Out of match: {len(labels)} cutoffs, {labels.sum()} followed by a shot")
    print(results.round(5).to_string(index=False), "\n")

    shipped_scores = pd.DataFrame([{"features": name, **scores(labels, np.array(p))} for name, p in in_sample.items()])
    print("Shipped weights (fitted on all six matches, so in-sample):")
    print(shipped_scores.round(5).to_string(index=False), "\n")

    by_match = pd.DataFrame({"match": groups, "label": labels})
    per_match = pd.DataFrame(
        {
            name: by_match.assign(p=predictions[name])
            .groupby("match")
            .apply(lambda g: brier_score_loss(g["label"], g["p"]), include_groups=False)
            for name in list(variants)[1:4]
        }
    )
    per_match.to_csv(HERE / "per_match_brier.csv")
    print("Brier by held-out match:")
    print(per_match.round(5).to_string())
