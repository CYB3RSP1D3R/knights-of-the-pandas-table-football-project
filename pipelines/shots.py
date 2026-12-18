"""The shot model (shot_prediction/event_model.py, task 3) trained on the features it computes from the grader's input,
scored and saved.

As the training notebook (archived_experiments/shots_prediction/Team_Tech2_Shots_Final_Handoff.ipynb) built it:
- cutoffs: every CUTOFF_STEP_S s of each half, with FIRST_CUTOFF_S s of the half before and HORIZON_S s after, and the
  ball in play at the cutoff;
- target: a shot (ShotAtGoal) by either side in the HORIZON_S s after the cutoff;
- model: missing numbers filled with the training median and standardised, categories one-hot encoded (unseen ones
  ignored), a logistic regression with regularisation C; a shot is called where its probability reaches THRESHOLD.
The features differ: they are event_model.shot_features of the history up to the cutoff in the kit's format
(pipelines.possession_data), what the model computes from the grader's input, instead of the notebook's from the raw
DFL files (carrier's role, ball height), which the grader's input does not have.

Scored by leave one match out on our DFL matches with the task's points (+3 right, -1 wrong, 0 abstain; here per
window), against "never a shot" and the weights saved in shot_prediction/ (in-sample for the matches they were fitted
on). Then fitted on all matches and saved to --weights: WEIGHTS_FILE with the matches it was trained on, and the
manifest updated; --skip-scoring does only that. Last, if the data folder holds the grader's held-out match
(data_loading.util.HELD_OUT_FOLDER), the saved model is scored on its cutoffs and the scores printed; it is never
trained on. --extra pff trains on the PFF FC World Cup 2022 games as well (data_loading.pff).

Each match's rows are cached in --cache, written so that a crash or a power cut cannot leave a broken file.

Example (from the repository root):
    python3 main.py shots
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_loading import pff
from data_loading.util import DATA_FOLDER, Progress, write_atomically
from pipelines.common import add_common_arguments, add_extra_argument, extra_matches, held_out_matches, matches, save
from pipelines.match_tables import CACHE
from pipelines.possession_data import match_halves
from shot_prediction import event_model as em

OUT = Path("outputs") / "shots"
WEIGHTS_FOLDER = Path("shot_prediction")
MANIFEST = "shot_model_manifest.json"
ROWS_VERSION = 1  # bump when the rows' contents change, so that the cached ones are rebuilt
CUTOFF_STEP_S, FIRST_CUTOFF_S, HORIZON_S = 5, em.FIRST_CUTOFF_S, 30
HALF_FIRST_FRAME = {"firstHalf": 10000, "secondHalf": em.SECOND_HALF_FIRST_FRAME}  # DFL's frame numbers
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
TARGET = "shot_next_30s"
C, THRESHOLD, SEED = 1.0, 0.5, 2098  # the notebook's
RIGHT, WRONG = 3, -1  # the task's points of a decision
MODEL, SAVED, NEVER = "retrained model", "saved weights", "never a shot"
PRINTED = ("scores",)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    add_extra_argument(parser)
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_FOLDER,
        help=f"the folder the model's {em.WEIGHTS_FILE} and {MANIFEST} are saved to (default {WEIGHTS_FOLDER})",
    )
    parser.add_argument("--skip-scoring", action="store_true", help="only fit the model on all matches and save it")


def cutoffs(fields: dict) -> np.ndarray:
    """The half's cutoff frames: every CUTOFF_STEP_S s with FIRST_CUTOFF_S s before and HORIZON_S s after inside
    the half, and the ball in play."""
    step, first, horizon = (seconds * em.FRAMERATE for seconds in (CUTOFF_STEP_S, FIRST_CUTOFF_S, HORIZON_S))
    frames = np.arange(first, len(fields["active"]) - horizon, step)
    return frames[fields["active"][frames]]


def half_rows(fields: dict, half: str) -> pd.DataFrame:
    """One row per cutoff of the half (fields in the kit's format): the cutoff, the target and the model's
    features (event_model.shot_features of the history up to it, with DFL's frame numbers)."""
    tracking = {name: fields[name] for name in ("home", "away", "ball", "possession", "active", "time")}
    tracking["frame"] = HALF_FIRST_FRAME[half] + np.arange(len(fields["active"]))
    shots = fields["event_time"][fields["event_type"] == "ShotAtGoal"]
    rows = []
    for cutoff in cutoffs(fields):
        cutoff_time = float(fields["time"][cutoff])
        history = {name: value[: cutoff + 1] for name, value in tracking.items()} | {"cutoff_time": cutoff_time}
        shot = ((shots > cutoff_time) & (shots <= cutoff_time + HORIZON_S)).any()
        rows.append({"cutoff": cutoff, TARGET: int(shot)} | em.shot_features(history))
    return pd.DataFrame(rows)


def match_rows(match: str, data_folder=DATA_FOLDER, cache=CACHE, overwrite: bool = False) -> tuple[pd.DataFrame, bool]:
    """half_rows of both halves of `match`, with match and half columns, cached in cache/shot_rows_v<ROWS_VERSION>/
    (rebuilt with `overwrite`); and whether they were computed rather than read from the cache."""
    name = match.removeprefix("DFL-MAT-")
    path = Path(cache) / f"shot_rows_v{ROWS_VERSION}" / f"{name}.parquet"
    if path.exists() and not overwrite:
        return pd.read_parquet(path), False
    halves = match_halves(match, data_folder, cache)
    table = pd.concat([half_rows(fields, half).assign(match=name, half_name=half) for half, fields in halves.items()])
    table = table.reset_index(drop=True)
    write_atomically(path, lambda file: table.to_parquet(file, index=False))
    return table, True


def training_table(found: list[str], data_folder=DATA_FOLDER, cache=CACHE, overwrite: bool = False) -> pd.DataFrame:
    """match_rows of the matches `found` in one table."""
    tables = []
    progress = Progress("shot rows of matches", len(found))
    for match in found:
        table, computed = match_rows(match, data_folder, cache, overwrite)
        tables.append(table)
        progress.step(match, computed)
    return pd.concat(tables, ignore_index=True)


def fitted_model(rows: pd.DataFrame) -> Pipeline:
    """The notebook's pipeline (imputation, scaling, one-hot encoding, logistic regression) fitted on `rows`."""
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]
    )
    preprocess = ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])
    classifier = LogisticRegression(C=C, max_iter=3000, solver="liblinear", random_state=SEED)
    model = Pipeline([("preprocess", preprocess), ("classifier", classifier)])
    return model.fit(rows[NUMERIC + CATEGORICAL], rows[TARGET])


def model_weights(model: Pipeline) -> dict[str, np.ndarray]:
    """The arrays of em.WEIGHTS_FILE from the fitted pipeline, as event_model.EventModel reads them (the notebook's
    export)."""
    preprocess = model.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["numeric"].named_steps
    levels = preprocess.named_transformers_["categorical"].named_steps["encode"].categories_
    classifier = model.named_steps["classifier"]
    return {
        "numeric_features": np.array(NUMERIC, dtype=str),
        "categorical_features": np.array(CATEGORICAL, dtype=str),
        "numeric_impute": np.asarray(numeric["impute"].statistics_, dtype=float),
        "numeric_mean": np.asarray(numeric["scale"].mean_, dtype=float),
        "numeric_scale": np.asarray(numeric["scale"].scale_, dtype=float),
        "categorical_levels_json": np.array(json.dumps([[str(level) for level in values] for values in levels])),
        "coefficients": np.asarray(classifier.coef_[0], dtype=float),
        "intercept": np.array(classifier.intercept_[0], dtype=float),
        "threshold": np.array(THRESHOLD),
    }


def saved_probabilities(folder: Path, rows: pd.DataFrame) -> np.ndarray:
    """(rows,) the shot probability of the model saved in `folder`, as event_model.EventModel computes it."""
    model = em.EventModel(folder)
    return np.array([model.shot_probability(row) for row in rows[NUMERIC + CATEGORICAL].to_dict("records")])


def scored(rows: pd.DataFrame, calls: dict[str, np.ndarray]) -> list[dict]:
    """One row per forecaster of `calls` ({name: (rows,) 1 a shot called, 0 not}) on `rows`: the windows, the
    shots, the calls, the right calls and the mean points per window."""
    truth = rows[TARGET].to_numpy()
    return [
        {
            "model": name,
            "windows": len(truth),
            "shots": int(truth.sum()),
            "calls": int(called.sum()),
            "right calls": int((called & truth).sum()),
            "mean points": float(np.where(called == truth, RIGHT, WRONG).mean()),
        }
        for name, called in calls.items()
    ]


def leave_one_match_out(table: pd.DataFrame) -> pd.DataFrame:
    """The scores of every held-out DFL match (the PFF games are only trained on) for the model fitted on the other
    matches, the weights saved in shot_prediction/ (if any) and never a shot."""
    results = []
    has_saved_weights = (WEIGHTS_FOLDER / em.WEIGHTS_FILE).exists()
    tested = [match for match in table["match"].unique() if not match.startswith(pff.PREFIX)]
    for test_match in tested:
        rows = table[table["match"] == test_match]
        retrained = fitted_model(table[table["match"] != test_match]).predict_proba(rows[NUMERIC + CATEGORICAL])[:, 1]
        calls = {MODEL: (retrained >= THRESHOLD).astype(int)}
        if has_saved_weights:
            calls[SAVED] = (saved_probabilities(WEIGHTS_FOLDER, rows) >= THRESHOLD).astype(int)
        calls[NEVER] = np.zeros(len(rows), dtype=int)
        results += [{"match": test_match} | row for row in scored(rows, calls)]
    return pd.DataFrame(results)


def summaries(by_match: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The scores pooled over every held-out window, and by held-out match."""
    counts = by_match.groupby("model", sort=False)[["windows", "shots", "calls", "right calls"]].sum()
    points = by_match.assign(total=by_match["mean points"] * by_match["windows"]).groupby("model", sort=False)["total"]
    counts["mean points"] = points.sum() / counts["windows"]
    return {"scores": counts.reset_index(), "scores_by_match": by_match}


def save_weights(table: pd.DataFrame, folder: Path) -> Path:
    """Fit the model on every row of `table` and save it to folder/em.WEIGHTS_FILE with the matches it was trained
    on, and the manifest (from `folder`, or shot_prediction/) with them and the share of windows with a shot. Checks
    that EventModel gives the fitted pipeline's probabilities. Returns the folder."""
    trained_on = sorted(table["match"].unique())
    print(f"shot model: fitting on {len(trained_on)} matches", flush=True)
    model = fitted_model(table)
    weights = model_weights(model) | {"trained_on": np.array(trained_on, dtype=str)}
    folder = Path(folder)
    write_atomically(folder / em.WEIGHTS_FILE, lambda file: np.savez(file, **weights))
    sample = table.sample(min(len(table), 500), random_state=SEED)
    expected = model.predict_proba(sample[NUMERIC + CATEGORICAL])[:, 1]
    assert np.allclose(saved_probabilities(folder, sample), expected, atol=1e-9), "the saved weights differ"
    source = folder / MANIFEST if (folder / MANIFEST).exists() else WEIGHTS_FOLDER / MANIFEST
    manifest = json.loads(source.read_text()) | {
        "training_matches": [match if match.startswith(pff.PREFIX) else f"DFL-MAT-{match}" for match in trained_on],
        "reference_prevalence": float(table[TARGET].mean()),
        "training_pipeline": "pipelines/shots.py (python3 main.py shots): features from the grader's input",
    }
    write_atomically(folder / MANIFEST, lambda file: file.write(json.dumps(manifest, indent=2).encode()))
    print(f"shot model: fitted on {len(trained_on)} matches, saved to {folder}", flush=True)
    return folder


def held_out_scores(folder: Path, data_folder=DATA_FOLDER, cache=CACHE) -> pd.DataFrame | None:
    """The scores of the model saved in `folder` and of never a shot on the cutoffs of each held-out match in
    `data_folder` (never trained on); None if there is none."""
    held_out = held_out_matches(data_folder)
    if not held_out:
        return None
    results = []
    for match in held_out:
        halves = match_halves(match, data_folder, cache)
        rows = pd.concat([half_rows(fields, half) for half, fields in halves.items()], ignore_index=True)
        calls = {
            "saved model": (saved_probabilities(folder, rows) >= THRESHOLD).astype(int),
            NEVER: np.zeros(len(rows), dtype=int),
        }
        results += [{"match": match} | row for row in scored(rows, calls)]
    return pd.DataFrame(results)


def run(args: argparse.Namespace) -> None:
    found = matches(args) + extra_matches(args)
    table = training_table(found, args.data_folder, args.cache, args.overwrite)
    print(f"training table: {len(table)} cutoffs, {int(table[TARGET].sum())} followed by a shot", flush=True)
    if not args.skip_scoring:
        args.out.mkdir(parents=True, exist_ok=True)
        save(summaries(leave_one_match_out(table)), args.out, PRINTED)
    folder = save_weights(table, args.weights)
    held_out = held_out_scores(folder, args.data_folder, args.cache)
    if held_out is not None:
        print("\nThe grader's held-out match, never trained on (printed only, not saved):")
        print(held_out.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())
