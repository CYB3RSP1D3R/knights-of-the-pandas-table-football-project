"""The ways of training the possession forecast that were compared before the submitted one was chosen
(pipelines/possession.py trains, scores and saves that one), scored the same way: leave one match out on the grader's
windows, the kit's macro F1 and switch-count MAE, and in how many held-out matches each variant beats the reference.

Two sets of variants of the label models:
- training: their training cutoffs ("every second", "grader's windows", "40 s in play before") by their features (the
  model's 50, "base", plus recent events and/or the smoothed kinematics of candidate_features.py); the reference is
  CURRENT, the training notebook's label models;
- tuning: SUBMITTED with another threshold of P(same side) below which the label flips (fixed, or chosen among
  THRESHOLDS on the training matches only, by leave one match out inside them), another regularisation C, or
  gradient-boosted trees instead of logistic regression; the reference is SUBMITTED.
Every variant's number of label changes comes from the submitted Poisson regression (possession.count_model).
possession_experiments.ipynb calls these functions to try other variants. The tables go to OUT/<set>/, where the
kinematics of every cutoff are cached too.

Example (from the repository root):
    python3 archived_experiments/possession_forecast/compare_variants.py --variants tuning
"""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import argparse  # noqa: E402
from typing import NamedTuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from data_loading.util import DATA_FOLDER, match_ids  # noqa: E402
from pipelines import possession  # noqa: E402
from pipelines.common import save  # noqa: E402
from pipelines.match_tables import CACHE  # noqa: E402
from possession_forecast import forecast_model as fm  # noqa: E402
from pipelines.possession_data import match_halves  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from candidate_features import KINEMATIC_FEATURES, kinematic_features  # noqa: E402

OUT = Path("experiments") / "possession_variants"  # the outputs stay there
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


class Variant(NamedTuple):
    """How the label models are trained: their training cutoffs (a key of POPULATIONS), features (a key of
    FEATURE_SETS), kind ("logistic" or "boosting"), the regularisation C of logistic ones and the threshold of
    P(same side) below which the label flips (None: chosen among THRESHOLDS inside each training fold)."""

    cutoffs: str
    features: str
    model: str = "logistic"
    c: float = possession.C
    threshold: float | None = 0.5

    def name(self) -> str:
        settings = [f"{self.cutoffs} / {self.features}"]
        if self.model != "logistic":
            settings.append(self.model)
        if self.c != possession.C:
            settings.append(f"C {self.c:g}")
        if self.threshold != 0.5:
            settings.append("threshold tuned" if self.threshold is None else f"threshold {self.threshold:g}")
        return ", ".join(settings)


CURRENT = Variant("every second", "base")  # the notebook's label models
SUBMITTED = Variant("every second", "base + events")  # the label models of pipelines/possession.py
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


def training_table(found: list[str], data_folder=DATA_FOLDER, cache=CACHE) -> tuple[pd.DataFrame, np.ndarray]:
    """possession.training_table of the matches `found`, with the KINEMATIC_FEATURES of every cutoff (cached in
    OUT/kinematics.parquet)."""
    table, futures = possession.training_table(found, data_folder, cache)
    kinematics_file = OUT / "kinematics.parquet"
    kinematics = pd.read_parquet(kinematics_file) if kinematics_file.exists() else pd.DataFrame({"match": []})
    if len(kinematics) != len(table) or set(kinematics["match"]) != set(table["match"]):
        kinematics = pd.concat([match_kinematics(table, match, data_folder, cache) for match in found])
        OUT.mkdir(parents=True, exist_ok=True)
        kinematics.to_parquet(kinematics_file, index=False)
    return table.merge(kinematics, on=["match", "half", "cutoff"], how="left"), futures


def match_kinematics(table: pd.DataFrame, match: str, data_folder=DATA_FOLDER, cache=CACHE) -> pd.DataFrame:
    """KINEMATIC_FEATURES at every cutoff of `match` in `table`, from the positions up to the cutoff, with the
    columns match, half and cutoff."""
    rows = []
    for half, fields in match_halves(match, data_folder, cache).items():
        cutoffs = table[(table["match"] == match.removeprefix("DFL-MAT-")) & (table["half"] == half)]
        for t, label in zip(cutoffs["cutoff"], cutoffs["label"]):
            values = kinematic_features(
                fields["home"][: t + 1], fields["away"][: t + 1], fields["ball"][: t + 1], label
            )
            rows.append(
                {"match": match.removeprefix("DFL-MAT-"), "half": half, "cutoff": t}
                | dict(zip(KINEMATIC_FEATURES, values))
            )
    print(f"{match}: kinematics done", flush=True)
    return pd.DataFrame(rows)


def fit_variant(table: pd.DataFrame, variant: Variant) -> Fitted:
    """`variant` fitted on the rows of `table`: possession.fit_weights with its cutoffs, features, C and threshold
    (0.5 when tuned), and the boosted classifiers if it has them."""
    features = FEATURE_SETS[variant.features]
    boosted = None
    if variant.model == "boosting":
        rows = table[table[POPULATIONS[variant.cutoffs]]]
        values = rows[features].to_numpy(float)
        boosted = [
            HistGradientBoostingClassifier(**BOOSTING).fit(values, rows[f"same_{k}"].to_numpy(int)) for k in fm.GRID
        ]
    threshold = 0.5 if variant.threshold is None else variant.threshold
    weights = possession.fit_weights(table, POPULATIONS[variant.cutoffs], features, variant.c, threshold)
    return Fitted(weights, boosted)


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
    return max(THRESHOLDS, key=lambda threshold: possession.macro_f1(truth, np.concatenate(predicted[threshold])))


def leave_one_match_out(table: pd.DataFrame, futures: np.ndarray, variants: list[Variant] = VARIANTS) -> pd.DataFrame:
    """One row per held-out match and variant (and the fallback), as possession.leave_one_match_out, with the flip
    threshold used (a tuned one is chosen on the other matches only). Variants that differ only in their threshold
    share one fit."""
    results = []
    for test_match in table.loc[table["graders"], "match"].unique():
        rows = table[(table["match"] == test_match) & table["graders"]]
        truth, labels = futures[rows["future_row"].to_numpy()], rows["label"].to_numpy()
        training = table[table["match"] != test_match]
        predicted = {possession.FALLBACK: (possession.held_constant(labels), np.nan)}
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
                    "model": name,
                    "windows": len(rows),
                    "threshold": threshold,
                    "macro_f1": possession.macro_f1(truth, forecast),
                    "switch_count_mae": possession.switch_count_mae(truth, forecast),
                    "sequences": forecast,
                    "truth": truth,
                }
            )
        print(f"held out {test_match}: done", flush=True)
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--variants",
        choices=list(VARIANT_SETS),
        default="training",
        help="the variants scored: 'training' (training cutoffs and features) or 'tuning' (SUBMITTED with another "
        "threshold, regularisation or label model) (default training)",
    )
    args = parser.parse_args()
    table, futures = training_table(match_ids(DATA_FOLDER))
    variants, reference = VARIANT_SETS[args.variants]
    out = OUT / args.variants
    out.mkdir(parents=True, exist_ok=True)
    results = leave_one_match_out(table, futures, variants)
    save(possession.summaries(results, reference.name()), out, possession.PRINTED)


if __name__ == "__main__":
    main()
