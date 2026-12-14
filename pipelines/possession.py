"""The possession forecast (possession_forecast/forecast_model.py) trained in several ways and scored as the course's
kit scores it: macro F1 over all forecast frames and the mean absolute error of the number of label changes per window.
Leave one match out, on the grader's windows only: a cutoff every 25 frames from 999 frames into a stretch of ball in
play, while the 1,000 frames after it stay in play (the rule that gives exactly the public match's windows).

The forecast's label models (one logistic model per horizon of 1 to 10 s) are trained on the cutoffs and features a
variant says; its number of label changes is the median of a Poisson regression on COUNT_FEATURES at COUNT_CUTOFFS:
- training cutoffs: "every second" (every 25 frames of the half, as the training notebook's Part P), "grader's windows"
  (the rule above), "40 s in play before" (the part of the rule a model can see at the cutoff);
- features: the model's 50 ("base"), plus recent events (forecast_model.EVENT_FEATURES) and/or smoothed kinematics
  (possession_forecast.candidate_features).
With --variants tuning, the variants are SUBMITTED with other settings of its models instead: the threshold of
P(same side) below which the label flips (fixed, or chosen among THRESHOLDS on the training matches only, by leave one
match out inside them), the regularisation C, and gradient-boosted trees instead of logistic regression. The
reference is the fallback: hold the last label, with two changes. SUBMITTED, the variant the submission uses, is then
fitted on all matches and its weights saved to --weights/forecast_weights.npz; --skip-scoring does only that.
possession_experiments.ipynb calls these functions to try other variants.

The matches are read in the kit's format from the raw files (possession_forecast.match_data), so the features are
those the grader's input gives. The training table is cached in --cache.

Example (from the repository root):
    python3 main.py possession --out experiments/possession_options
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from data_loading.util import DATA_FOLDER
from pipelines.common import add_common_arguments, matches, save
from pipelines.match_tables import CACHE
from possession_forecast import forecast_model as fm
from possession_forecast.candidate_features import KINEMATIC_FEATURES, kinematic_features
from possession_forecast.match_data import match_halves

OUT = Path("outputs") / "possession"
WEIGHTS_FOLDER = Path("possession_forecast")
TABLE_VERSION = 7  # bump when the training table's contents change, so the cached one is rebuilt
STEP = 25  # frames between cutoffs
FIRST_CUTOFF = 2 * STEP  # the notebook's first training cutoff of a half
C = 0.1  # the notebook's regularisation of the logistic models
THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7)  # flip thresholds of P(same side) a tuned variant chooses from
BOOSTING = {  # gradient-boosted trees for the label models: shallow, slow learning, early stopping
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "random_state": 0,
}
POPULATIONS = {
    "every second": "on_grid",
    "grader's windows": "graders",
    "40 s in play before": "in_play_before",
}
FEATURE_SETS = {
    "base": fm.FEATURES,
    "base + kinematics": fm.FEATURES + KINEMATIC_FEATURES,
    "base + events": fm.FEATURES + fm.EVENT_FEATURES,
    "base + kinematics + events": fm.FEATURES + KINEMATIC_FEATURES + fm.EVENT_FEATURES,
}
COUNT_CUTOFFS, COUNT_FEATURES = "40 s in play before", fm.FEATURES  # what the count regression is fitted on
POISSON_ALPHA = 1e-3  # L2 penalty of the Poisson regression on standardised features
FALLBACK = "hold, 2 changes (fallback)"
PRINTED = ("scores", "matches_won")


class Variant(NamedTuple):
    """How the label models are trained: their training cutoffs (a key of POPULATIONS), features (a key of
    FEATURE_SETS), kind ("logistic" or "boosting"), the regularisation C of logistic ones and the threshold of
    P(same side) below which the label flips (None: chosen among THRESHOLDS inside each training fold)."""

    cutoffs: str
    features: str
    model: str = "logistic"
    c: float = C
    threshold: float | None = 0.5

    def name(self) -> str:
        settings = [f"{self.cutoffs} / {self.features}"]
        if self.model != "logistic":
            settings.append(self.model)
        if self.c != C:
            settings.append(f"C {self.c:g}")
        if self.threshold != 0.5:
            settings.append("threshold tuned" if self.threshold is None else f"threshold {self.threshold:g}")
        return ", ".join(settings)


CURRENT = Variant("every second", "base")  # the notebook's label models
SUBMITTED = Variant("every second", "base + events")
VARIANTS = [Variant(cutoffs, features) for cutoffs in POPULATIONS for features in FEATURE_SETS]
TUNING_VARIANTS = [  # SUBMITTED with another flip threshold, regularisation or kind of model
    CURRENT,
    SUBMITTED,
    *[SUBMITTED._replace(threshold=threshold) for threshold in THRESHOLDS[1:]],
    *[SUBMITTED._replace(c=c) for c in (0.01, 1.0)],
    SUBMITTED._replace(threshold=None),
    SUBMITTED._replace(model="boosting"),
    SUBMITTED._replace(model="boosting", threshold=None),
]
VARIANT_SETS = {"training": (VARIANTS, CURRENT), "tuning": (TUNING_VARIANTS, SUBMITTED)}  # variants, reference


class Fitted(NamedTuple):
    """A variant fitted on some matches: the arrays of fm.WEIGHTS_FILE (logistic models even for a boosted variant)
    and, for a boosted one, one classifier per horizon."""

    weights: dict[str, np.ndarray]
    boosted: list | None


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    parser.add_argument(
        "--variants",
        choices=list(VARIANT_SETS),
        default="training",
        help="the variants scored: 'training' (training cutoffs and features) or 'tuning' (SUBMITTED with another "
        "threshold, regularisation or label model) (default training)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_FOLDER,
        help=f"the folder SUBMITTED's {fm.WEIGHTS_FILE} is saved to (default {WEIGHTS_FOLDER})",
    )
    parser.add_argument("--skip-scoring", action="store_true", help="only fit SUBMITTED on all matches and save it")


def graders_cutoffs(active: np.ndarray) -> np.ndarray:
    """Cutoffs of the grader's rule: every STEP frames from 999 frames into a stretch of ball in play, while the
    N_FUTURE frames after the cutoff stay in it."""
    edges = np.diff(np.r_[0, active.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1  # first and last frame of each stretch
    return np.array(
        [t for s, e in zip(starts, ends) for t in range(s + fm.N_FUTURE - 1, e - fm.N_FUTURE + 1, STEP)], dtype=int
    )


def half_rows(fields: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per cutoff of the half (every STEP frames, and the grader's cutoffs): which populations it belongs
    to, the label at the cutoff, every feature (fm.feature_values, as the model computes them, and the kinematics),
    whether the same side has the ball at each horizon of fm.GRID and the number of label changes in the N_FUTURE
    frames after it. Also the future labels of the grader's
    cutoffs, (cutoffs, N_FUTURE)."""
    frames, active, possession = len(fields["active"]), fields["active"], fields["possession"]
    grid = np.arange(FIRST_CUTOFF, frames - fm.N_FUTURE, STEP)
    graders = graders_cutoffs(active)
    in_play = np.r_[0, np.cumsum(active)]  # in_play[i]: frames in play before frame i
    events = fm.event_table(fields)  # once per half: event_features keeps only those known at each cutoff
    on_grid, graders_set = set(grid.tolist()), set(graders.tolist())
    rows, futures = [], []
    for t in np.union1d(grid, graders):
        prefix = {name: fields[name][: t + 1] for name in ("possession", "active", "ball", "home", "away")}
        arrays = fm.parse_tracking(prefix) | {"events": events, "cutoff_time": float(fields["time"][t])}
        label = fm._ffill(arrays.pop("lab")).astype(int)
        current = int(label[-1])
        future = possession[t + 1 : t + 1 + fm.N_FUTURE].astype(int)
        row = {
            "cutoff": t,
            "on_grid": t in on_grid,
            "graders": t in graders_set,
            "in_play_before": t >= fm.N_FUTURE - 1 and in_play[t + 1] - in_play[t + 1 - fm.N_FUTURE] == fm.N_FUTURE,
            "label": current,
            "n_switches": fm.count_switches(future),
        }
        row |= fm.feature_values(label, **arrays)
        row |= dict(
            zip(KINEMATIC_FEATURES, kinematic_features(prefix["home"], prefix["away"], prefix["ball"], current))
        )
        row |= {f"same_{k}": int(future[k - 1] == current) for k in fm.GRID}
        rows.append(row)
        if t in graders_set:
            futures.append(future)
    return pd.DataFrame(rows), np.array(futures, dtype=np.int8).reshape(-1, fm.N_FUTURE)


def training_table(
    found: list[str], data_folder=DATA_FOLDER, cache=CACHE, overwrite: bool = False
) -> tuple[pd.DataFrame, np.ndarray]:
    """half_rows of every half of the matches `found`, with match and half columns, and the future labels of the
    grader's cutoffs, (cutoffs, N_FUTURE); a grader's cutoff's row of them is its column future_row. Cached in
    `cache` (rebuilt with `overwrite`)."""
    table_file = Path(cache) / f"possession_table_v{TABLE_VERSION}.parquet"
    futures_file = table_file.with_suffix(".npy")
    if table_file.exists() and futures_file.exists() and not overwrite:
        table = pd.read_parquet(table_file)
        if set(table["match"]) == {match.removeprefix("DFL-MAT-") for match in found}:
            return with_future_rows(table), np.load(futures_file)
    tables, futures = [], []
    for match in found:
        for half, fields in match_halves(match, data_folder, cache).items():
            rows, future = half_rows(fields)
            tables.append(rows.assign(match=match.removeprefix("DFL-MAT-"), half=half))
            futures.append(future)
        print(f"{match}: training rows done", flush=True)
    table, futures = pd.concat(tables, ignore_index=True), np.concatenate(futures)
    table.to_parquet(table_file, index=False)
    np.save(futures_file, futures)
    return with_future_rows(table), futures


def with_future_rows(table: pd.DataFrame) -> pd.DataFrame:
    """`table` with the column future_row: the row of the future labels of each grader's cutoff, -1 for others."""
    return table.assign(future_row=np.where(table["graders"], table["graders"].cumsum() - 1, -1))


def fit_variant(table: pd.DataFrame, variant: Variant) -> Fitted:
    """`variant` fitted on the rows of `table`: fit_weights, and the boosted classifiers if it has them."""
    boosted = None
    if variant.model == "boosting":
        rows = table[table[POPULATIONS[variant.cutoffs]]]
        features = rows[FEATURE_SETS[variant.features]].to_numpy(float)
        boosted = [
            HistGradientBoostingClassifier(**BOOSTING).fit(features, rows[f"same_{k}"].to_numpy(int)) for k in fm.GRID
        ]
    return Fitted(fit_weights(table, variant), boosted)


def fit_weights(table: pd.DataFrame, variant: Variant) -> dict[str, np.ndarray]:
    """The arrays of fm.WEIGHTS_FILE for `variant`, fitted on `table`: the logistic 'labels' models (does the same
    side have the ball at each horizon of fm.GRID) on the variant's training cutoffs, the flip threshold (0.5 when the
    variant's is tuned) and the 'count' model (count_model)."""
    rows = table[table[POPULATIONS[variant.cutoffs]]]
    same_side = [rows[f"same_{k}"].to_numpy(int) for k in fm.GRID]
    labels = logistic_models("labels", rows[FEATURE_SETS[variant.features]], same_side, variant.c)
    weights = labels | {"labels_threshold": np.array(0.5 if variant.threshold is None else variant.threshold)}
    return weights | count_model(table)


def standardised(features: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The values of `features`, missing ones filled with the column's median, then standardised; and the arrays that
    do it, as fm.ForecastModel reads them: features (the names), fill, mean and sd."""
    values = features.to_numpy(float)
    fill = np.nanmedian(values, axis=0)
    values = np.where(np.isnan(values), fill, values)
    mean, sd = values.mean(axis=0), values.std(axis=0)
    sd[sd == 0] = 1.0
    scaling = {"features": np.array(features.columns, dtype=str), "fill": fill, "mean": mean, "sd": sd}
    return (values - mean) / sd, scaling


def logistic_models(model: str, features: pd.DataFrame, targets: list[np.ndarray], c: float) -> dict[str, np.ndarray]:
    """<model>_features, _fill, _mean, _sd, _coef and _intercept: one logistic regression per target with
    regularisation `c` on the standardised `features`, as the notebook's fit_forecast_weights."""
    values, scaling = standardised(features)
    fits = [logistic(values, target, c) for target in targets]
    arrays = scaling | {"coef": np.array([coef for coef, _ in fits]), "intercept": np.array([b for _, b in fits])}
    return {f"{model}_{name}": value for name, value in arrays.items()}


def count_model(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """count_features, _fill, _mean, _sd, _coef and _intercept: a Poisson regression (log link, L2 penalty
    POISSON_ALPHA) of the number of label changes on the standardised COUNT_FEATURES at the COUNT_CUTOFFS of
    `table`."""
    rows = table[table[POPULATIONS[COUNT_CUTOFFS]]]
    values, scaling = standardised(rows[COUNT_FEATURES])
    regression = PoissonRegressor(alpha=POISSON_ALPHA, max_iter=1000).fit(values, rows["n_switches"].to_numpy())
    arrays = scaling | {"coef": regression.coef_, "intercept": np.array(regression.intercept_)}
    return {f"count_{name}": value for name, value in arrays.items()}


def logistic(features: np.ndarray, target: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    """Coefficients and intercept of a logistic regression with regularisation `c`; a target with one class gives a
    constant model."""
    if len(np.unique(target)) < 2:
        return np.zeros(features.shape[1]), 10.0 if target[0] else -10.0
    model = LogisticRegression(C=c, max_iter=3000).fit(features, target)
    return model.coef_[0], float(model.intercept_[0])


def probabilities(fitted: Fitted, rows: pd.DataFrame) -> np.ndarray:
    """(rows, horizons) P(same side) from the features of the rows, as fm.ForecastModel computes it, or from the
    boosted classifiers when the variant has them."""
    if fitted.boosted is not None:
        features = rows[list(fitted.weights["labels_features"])].to_numpy(float)
        return np.column_stack([classifier.predict_proba(features)[:, 1] for classifier in fitted.boosted])
    model = fm.ForecastModel(weights=fitted.weights)
    return np.array([model.probabilities(row) for row in rows.to_dict("records")])


def switch_counts(fitted: Fitted, rows: pd.DataFrame) -> np.ndarray:
    """(rows,) the number of label changes of each row's window, as fm.ForecastModel sets it."""
    model = fm.ForecastModel(weights=fitted.weights)
    return np.array([model.switches(row) for row in rows.to_dict("records")])


def sequences(labels: np.ndarray, p_same: np.ndarray, counts: np.ndarray, threshold: float) -> np.ndarray:
    """(rows, N_FUTURE) the label sequences of fm.assemble_sequence from the output of probabilities and
    switch_counts."""
    return np.array(
        [
            fm.assemble_sequence(label, same, count, threshold=threshold)
            for label, same, count in zip(labels, p_same, counts)
        ]
    )


def tuned_threshold(table: pd.DataFrame, futures: np.ndarray, variant: Variant) -> float:
    """The threshold of THRESHOLDS with the highest macro F1 on the grader's windows of `table`, each match's windows
    forecast by `variant` fitted on the other matches of `table` (leave one match out inside `table`)."""
    truth, predicted = [], {threshold: [] for threshold in THRESHOLDS}
    for match in table["match"].unique():
        rows = table[(table["match"] == match) & table["graders"]]
        fitted = fit_variant(table[table["match"] != match], variant)
        p_same, counts = probabilities(fitted, rows), switch_counts(fitted, rows)
        truth.append(futures[rows["future_row"].to_numpy()])
        for threshold in THRESHOLDS:
            predicted[threshold].append(sequences(rows["label"].to_numpy(), p_same, counts, threshold))
    truth = np.concatenate(truth)
    return max(THRESHOLDS, key=lambda threshold: macro_f1(truth, np.concatenate(predicted[threshold])))


def held_constant(labels: np.ndarray) -> np.ndarray:
    """(windows, N_FUTURE) the label at each cutoff held, with fm.SWITCHES changes added as the model adds them."""
    return np.array([fm.assemble_sequence(label, np.ones(len(fm.GRID)), fm.SWITCHES) for label in labels])


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    """The kit's macro F1: the F1 of Home (1) and of Away (2) over all frames of all windows, averaged."""
    values = []
    for label in (1, 2):
        hits = np.sum((truth == label) & (predicted == label))
        wrong = np.sum((truth != label) & (predicted == label)) + np.sum((truth == label) & (predicted != label))
        values.append(2 * hits / (2 * hits + wrong) if hits + wrong else 0.0)
    return float(np.mean(values))


def switch_count_mae(truth: np.ndarray, predicted: np.ndarray) -> float:
    """The kit's mean absolute error of the number of label changes per window."""
    return float(np.abs(changes_per_window(truth) - changes_per_window(predicted)).mean())


def changes_per_window(labels: np.ndarray) -> np.ndarray:
    """(windows,) the number of label changes in each row of `labels`."""
    return np.sum(np.diff(labels, axis=1) != 0, axis=1)


def leave_one_match_out(table: pd.DataFrame, futures: np.ndarray, variants: list[Variant] = VARIANTS) -> pd.DataFrame:
    """One row per held-out match and variant (and the fallback): its macro F1 and switch-count MAE on the
    match's grader's windows, with the models trained on the other matches, the flip threshold used (a tuned one is
    chosen on the other matches only); also its sequences and the truth. Variants that differ only in their
    threshold share one fit."""
    results = []
    for test_match in table.loc[table["graders"], "match"].unique():
        rows = table[(table["match"] == test_match) & table["graders"]]
        truth, labels = futures[rows["future_row"].to_numpy()], rows["label"].to_numpy()
        training = table[table["match"] != test_match]
        predicted = {FALLBACK: (held_constant(labels), np.nan)}
        fitted = {}  # probabilities and switch counts of each fit, by the variant with threshold 0.5
        for variant in variants:
            fit = variant._replace(threshold=0.5)
            if fit not in fitted:
                model = fit_variant(training, fit)
                fitted[fit] = probabilities(model, rows), switch_counts(model, rows)
            threshold = variant.threshold if variant.threshold is not None else tuned_threshold(training, futures, fit)
            predicted[variant.name()] = (sequences(labels, *fitted[fit], threshold), threshold)
        for name, (forecast, threshold) in predicted.items():
            results.append(
                {
                    "match": test_match,
                    "variant": name,
                    "windows": len(rows),
                    "threshold": threshold,
                    "macro_f1": macro_f1(truth, forecast),
                    "switch_count_mae": switch_count_mae(truth, forecast),
                    "sequences": forecast,
                    "truth": truth,
                }
            )
        print(f"held out {test_match}: done", flush=True)
    return pd.DataFrame(results)


def summaries(results: pd.DataFrame, reference: Variant = CURRENT) -> dict[str, pd.DataFrame]:
    """The scores pooled over every held-out window, by held-out match, and, if `reference` is among the variants,
    in how many held-out matches each variant beats it on each metric."""
    pooled = []
    for name, group in results.groupby("variant", sort=False):
        truth, sequences = np.concatenate(group["truth"].to_list()), np.concatenate(group["sequences"].to_list())
        pooled.append(
            {
                "variant": name,
                "windows": len(truth),
                "macro_f1": macro_f1(truth, sequences),
                "switch_count_mae": switch_count_mae(truth, sequences),
            }
        )
    by_match = results.drop(columns=["sequences", "truth"])
    tables = {"scores": pd.DataFrame(pooled), "scores_by_match": by_match}
    current = by_match[by_match["variant"] == reference.name()].set_index("match")
    if current.empty:
        return tables
    won = []
    for name, group in by_match.groupby("variant", sort=False):
        group = group.set_index("match")
        won.append(
            {
                "variant": name,
                "compared with": reference.name(),
                "matches with higher F1": int((group["macro_f1"] > current["macro_f1"]).sum()),
                "matches with lower MAE": int((group["switch_count_mae"] < current["switch_count_mae"]).sum()),
                "matches": len(group),
            }
        )
    return tables | {"matches_won": pd.DataFrame(won)}


def save_weights(table: pd.DataFrame, futures: np.ndarray, folder: Path, variant: Variant = SUBMITTED) -> Path:
    """Fit `variant` (logistic models only) on every row of `table` and save its weights, with the matches it
    was trained on, as folder/fm.WEIGHTS_FILE; a tuned threshold is chosen on all matches. Returns the file's path."""
    if variant.model != "logistic":
        raise ValueError(f"{fm.WEIGHTS_FILE} holds logistic models only, not {variant.model}")
    if variant.threshold is None:
        variant = variant._replace(threshold=tuned_threshold(table, futures, variant))
    weights = fit_weights(table, variant) | {"trained_on": np.array(sorted(table["match"].unique()), dtype=str)}
    path = Path(folder) / fm.WEIGHTS_FILE
    np.savez(path, **weights)
    print(f"{variant.name()}: fitted on {len(weights['trained_on'])} matches, saved to {path}", flush=True)
    return path


def run(args: argparse.Namespace) -> None:
    found = matches(args)
    table, futures = training_table(found, args.data_folder, args.cache, args.overwrite)
    print(f"training table: {len(table)} cutoffs, {int(table['graders'].sum())} of them grader's windows", flush=True)
    if not args.skip_scoring:
        variants, reference = VARIANT_SETS[args.variants]
        args.out.mkdir(parents=True, exist_ok=True)
        save(summaries(leave_one_match_out(table, futures, variants), reference), args.out, PRINTED)
    save_weights(table, futures, args.weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())
