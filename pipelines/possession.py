"""The possession forecast (possession_forecast/forecast_model.py) trained as submitted, scored and saved.

Scored as the course's kit scores it: macro F1 over all forecast frames and the mean absolute error of the number of
label changes per window. Leave one match out, on the grader's windows only: a cutoff every 25 frames from 999 frames
into a stretch of ball in play, while the 1,000 frames after it stay in play (the rule that gives exactly the public
match's windows). The reference is the fallback: hold the last label, with two changes.

The model, as the submission trains it:
- label models: one logistic model per horizon of 1 to 10 s, with regularisation C, on LABEL_FEATURES (the model's 50
  features, the recent events, the last event's type and side and whether it was a failed pass, and whether the side
  in possession is the home side) at LABEL_CUTOFFS (every 25 frames of each half, as the training notebook's Part P);
  the label flips where P(same side) falls below THRESHOLD;
- number of label changes: the median of a Poisson regression on COUNT_FEATURES (the 50) at COUNT_CUTOFFS (those with
  the ball in play over the 40 s before them).
Then it is fitted on all matches and its weights saved to --weights/forecast_weights.npz; --skip-scoring does only
that. Last, if the data folder holds the grader's held-out match (data_loading.util.HELD_OUT_FOLDER), the saved model
and the fallback are scored on it and the scores printed; it is never trained on. The other ways of training it that
were compared are in archived_experiments/possession_forecast/.

--extra pff trains on the PFF FC World Cup 2022 games as well (data_loading.pff); only our DFL matches are held out
and scored. The matches are read in the kit's format from the raw files (pipelines.possession_data), so the features
are those the grader's input gives. With --fast-paced-extra, only the outside games whose possession changes as
often as in our matches are kept: at least as many switches per minute of ball in play as our slowest match.

Every finished step is saved in --cache (each match's training rows, each held-out match's forecasts), written so
that a crash or a power cut cannot leave a broken file: run the same command again and it carries on from there.

Example (from the repository root):
    python3 main.py possession
    python3 main.py possession --extra pff
    python3 main.py possession --extra pff --fast-paced-extra
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, PoissonRegressor

from data_loading import pff
from data_loading.util import DATA_FOLDER, Progress, write_atomically
from pipelines.common import add_common_arguments, add_extra_argument, extra_matches, held_out_matches, matches, save
from pipelines.match_tables import CACHE
from possession_forecast import forecast_model as fm
from pipelines.possession_data import match_halves

OUT = Path("outputs") / "possession"
WEIGHTS_FOLDER = Path("possession_forecast")
TABLE_VERSION = 11  # bump when the training table's contents change, so the cached one is rebuilt
STEP = 25  # frames between cutoffs
FIRST_CUTOFF = 2 * STEP  # the notebook's first training cutoff of a half
LABEL_CUTOFFS, LABEL_FEATURES = "on_grid", fm.ALL_FEATURES  # what the label models are fitted on
C = 0.1  # the notebook's regularisation of the logistic models
THRESHOLD = 0.5  # the label flips where P(same side) falls below it
COUNT_CUTOFFS, COUNT_FEATURES = "in_play_before", fm.FEATURES  # what the count regression is fitted on
POISSON_ALPHA = 1e-3  # L2 penalty of the Poisson regression on standardised features
MODEL = "forecast model"
FALLBACK = "hold, 2 changes (fallback)"
PRINTED = ("scores", "matches_won")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    add_extra_argument(parser)
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_FOLDER,
        help=f"the folder the model's {fm.WEIGHTS_FILE} is saved to (default {WEIGHTS_FOLDER})",
    )
    parser.add_argument("--skip-scoring", action="store_true", help="only fit the model on all matches and save it")
    parser.add_argument(
        "--fast-paced-extra",
        action="store_true",
        help="keep only the --extra games with at least as many switches per minute in play as our slowest match",
    )


def graders_cutoffs(active: np.ndarray) -> np.ndarray:
    """Cutoffs of the grader's rule: every STEP frames from 999 frames into a stretch of ball in play, while the
    N_FUTURE frames after the cutoff stay in it."""
    edges = np.diff(np.r_[0, active.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1  # first and last frame of each stretch
    return np.array(
        [t for s, e in zip(starts, ends) for t in range(s + fm.N_FUTURE - 1, e - fm.N_FUTURE + 1, STEP)], dtype=int
    )


def half_rows(fields: dict, with_grid: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per cutoff of the half (every STEP frames unless not `with_grid`, and the grader's cutoffs): which
    cutoffs it belongs to (on_grid, graders, in_play_before), the label at the cutoff, every feature
    (fm.feature_values, as the model computes them), whether the same side has the ball at each horizon of fm.GRID
    and the number of label changes in the N_FUTURE frames after it. Also the future labels of the grader's cutoffs,
    (cutoffs, N_FUTURE)."""
    frames, active, possession = len(fields["active"]), fields["active"], fields["possession"]
    grid = np.arange(FIRST_CUTOFF, frames - fm.N_FUTURE, STEP) if with_grid else np.array([], dtype=int)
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
        row |= {f"same_{k}": int(future[k - 1] == current) for k in fm.GRID}
        rows.append(row)
        if t in graders_set:
            futures.append(future)
    return pd.DataFrame(rows), np.array(futures, dtype=np.int8).reshape(-1, fm.N_FUTURE)


def training_table(
    found: list[str], data_folder=DATA_FOLDER, cache=CACHE, overwrite: bool = False
) -> tuple[pd.DataFrame, np.ndarray]:
    """match_rows of the matches `found` in one table, and the future labels of their grader's cutoffs,
    (cutoffs, N_FUTURE); a grader's cutoff's row of them is its column future_row."""
    tables, futures = [], []
    progress = Progress("training rows of matches", len(found))
    for match in found:
        rows, future, computed = match_rows(match, data_folder, cache, overwrite)
        tables.append(rows)
        futures.append(future)
        progress.step(match, computed)
    return with_future_rows(pd.concat(tables, ignore_index=True)), np.concatenate(futures)


def match_rows(match: str, data_folder=DATA_FOLDER, cache=CACHE, overwrite: bool = False):
    """half_rows of both halves of `match`, with match and half columns, and the future labels of its grader's
    cutoffs; cached in cache/possession_rows_v<TABLE_VERSION>/ (rebuilt with `overwrite`). Also whether they were
    computed rather than read from the cache."""
    name = match.removeprefix("DFL-MAT-")
    table_file = Path(cache) / f"possession_rows_v{TABLE_VERSION}" / f"{name}.parquet"
    futures_file = table_file.with_suffix(".npy")
    if table_file.exists() and futures_file.exists() and not overwrite:
        return pd.read_parquet(table_file), np.load(futures_file), False
    tables, futures = [], []
    for half, fields in match_halves(match, data_folder, cache).items():
        rows, future = half_rows(fields)
        tables.append(rows.assign(match=name, half=half))
        futures.append(future)
    table, futures = pd.concat(tables, ignore_index=True), np.concatenate(futures)
    write_atomically(futures_file, lambda file: np.save(file, futures))
    write_atomically(table_file, lambda file: table.to_parquet(file, index=False))
    return table, futures, True


def with_future_rows(table: pd.DataFrame) -> pd.DataFrame:
    """`table` with the column future_row: the row of the future labels of each grader's cutoff, -1 for others."""
    return table.assign(future_row=np.where(table["graders"], table["graders"].cumsum() - 1, -1))


def fit_weights(
    table: pd.DataFrame,
    label_cutoffs: str = LABEL_CUTOFFS,
    label_features: list[str] = LABEL_FEATURES,
    c: float = C,
    threshold: float = THRESHOLD,
) -> dict[str, np.ndarray]:
    """The arrays of fm.WEIGHTS_FILE fitted on `table`: the logistic 'labels' models (does the same side have the ball
    at each horizon of fm.GRID) on `label_features` at the cutoffs of the column `label_cutoffs`, with regularisation
    `c`; the flip `threshold`; and the 'count' model (count_model). The defaults are the submitted model's."""
    rows = table[table[label_cutoffs]]
    same_side = [rows[f"same_{k}"].to_numpy(int) for k in fm.GRID]
    labels = logistic_models("labels", rows[label_features], same_side, c)
    return labels | {"labels_threshold": np.array(threshold)} | count_model(table)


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
    rows = table[table[COUNT_CUTOFFS]]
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


def forecasts(weights: dict[str, np.ndarray], rows: pd.DataFrame) -> np.ndarray:
    """(rows, N_FUTURE) the labels fm.ForecastModel with `weights` forecasts from each row's label and features."""
    model = fm.ForecastModel(weights=weights)
    return np.array([model.predict_from_features(row["label"], row) for row in rows.to_dict("records")])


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


def leave_one_match_out(table: pd.DataFrame, futures: np.ndarray, cache=CACHE) -> pd.DataFrame:
    """One row per held-out match (each DFL match in turn, the PFF games only trained on) for the model (fitted on the
    other matches) and the fallback: the macro F1 and switch-count MAE on the match's grader's windows; also the
    sequences and the truth. Each held-out match's forecasts are cached in `cache` (fold_file)."""
    tested = [match for match in table.loc[table["graders"], "match"].unique() if not match.startswith(pff.PREFIX)]
    results = []
    progress = Progress("held-out matches", len(tested))
    for test_match in tested:
        rows = table[(table["match"] == test_match) & table["graders"]]
        truth = futures[rows["future_row"].to_numpy()]
        path = fold_file(cache, table, test_match)
        computed = not path.exists()
        if computed:
            predicted = {
                MODEL: forecasts(fit_weights(table[table["match"] != test_match]), rows),
                FALLBACK: held_constant(rows["label"].to_numpy()),
            }
            arrays = {"model": predicted[MODEL], "fallback": predicted[FALLBACK]}
            write_atomically(path, lambda file: np.savez(file, **arrays))
        else:
            with np.load(path, allow_pickle=False) as saved:
                predicted = {MODEL: saved["model"], FALLBACK: saved["fallback"]}
        results += scored(test_match, truth, predicted)
        progress.step(f"{test_match} held out", computed)
    return pd.DataFrame(results)


def fold_file(cache, table: pd.DataFrame, test_match: str) -> Path:
    """The cache file of the forecasts of `test_match` held out, keyed by the matches trained on, the settings and the
    code of this pipeline and of the model, so that any change to them computes it again."""
    keys = [test_match, *sorted(set(table["match"]) - {test_match}), str(TABLE_VERSION)]
    keys += [str(setting) for setting in (LABEL_CUTOFFS, LABEL_FEATURES, C, THRESHOLD, COUNT_CUTOFFS, POISSON_ALPHA)]
    digest = hashlib.sha1("|".join(keys).encode())
    for module in (__file__, fm.__file__):
        digest.update(Path(module).read_bytes())
    return Path(cache) / "possession_folds" / f"{test_match}_{digest.hexdigest()[:16]}.npz"


def scored(match: str, truth: np.ndarray, predicted: dict[str, np.ndarray]) -> list[dict]:
    """One row per forecaster of `predicted` ({name: sequences}) with its macro F1 and switch-count MAE against
    `truth` on the windows of `match`, and the sequences and truth."""
    return [
        {
            "match": match,
            "model": name,
            "windows": len(truth),
            "macro_f1": macro_f1(truth, sequences),
            "switch_count_mae": switch_count_mae(truth, sequences),
            "sequences": sequences,
            "truth": truth,
        }
        for name, sequences in predicted.items()
    ]


def summaries(results: pd.DataFrame, reference: str = FALLBACK) -> dict[str, pd.DataFrame]:
    """The scores pooled over every held-out window, by held-out match, and, if `reference` is one of the results'
    models, in how many held-out matches each model beats it on each metric."""
    pooled = []
    for name, group in results.groupby("model", sort=False):
        truth, sequences = np.concatenate(group["truth"].to_list()), np.concatenate(group["sequences"].to_list())
        pooled.append(
            {
                "model": name,
                "windows": len(truth),
                "macro_f1": macro_f1(truth, sequences),
                "switch_count_mae": switch_count_mae(truth, sequences),
            }
        )
    by_match = results.drop(columns=["sequences", "truth"])
    tables = {"scores": pd.DataFrame(pooled), "scores_by_match": by_match}
    reference_scores = by_match[by_match["model"] == reference].set_index("match")
    if reference_scores.empty:
        return tables
    won = []
    for name, group in by_match.groupby("model", sort=False):
        group = group.set_index("match")
        won.append(
            {
                "model": name,
                "compared with": reference,
                "matches with higher F1": int((group["macro_f1"] > reference_scores["macro_f1"]).sum()),
                "matches with lower MAE": int((group["switch_count_mae"] < reference_scores["switch_count_mae"]).sum()),
                "matches": len(group),
            }
        )
    return tables | {"matches_won": pd.DataFrame(won)}


def save_weights(table: pd.DataFrame, folder: Path) -> Path:
    """Fit the model on every row of `table` and save its weights, with the matches it was trained on, as
    folder/fm.WEIGHTS_FILE. Returns the file's path."""
    print(f"{MODEL}: fitting on {table['match'].nunique()} matches", flush=True)
    weights = fit_weights(table) | {"trained_on": np.array(sorted(table["match"].unique()), dtype=str)}
    path = Path(folder) / fm.WEIGHTS_FILE
    write_atomically(path, lambda file: np.savez(file, **weights))
    print(f"{MODEL}: fitted on {len(weights['trained_on'])} matches, saved to {path}", flush=True)
    return path


def held_out_scores(weights_file: Path, data_folder=DATA_FOLDER, cache=CACHE) -> pd.DataFrame | None:
    """The macro F1 and switch-count MAE of the model saved in `weights_file` and of the fallback on the grader's
    windows of each held-out match in `data_folder` (never trained on); None if there is none."""
    held_out = held_out_matches(data_folder)
    if not held_out:
        return None
    with np.load(weights_file, allow_pickle=False) as saved:
        weights = {name: saved[name] for name in saved.files}
    results = []
    for match in held_out:
        tables, futures = [], []
        for fields in match_halves(match, data_folder, cache).values():
            rows, future = half_rows(fields, with_grid=False)
            tables.append(rows)
            futures.append(future)
        rows, truth = pd.concat(tables, ignore_index=True), np.concatenate(futures)
        predicted = {MODEL: forecasts(weights, rows), FALLBACK: held_constant(rows["label"].to_numpy())}
        results += scored(match, truth, predicted)
    return pd.DataFrame(results).drop(columns=["sequences", "truth"])


def switches_per_minute_in_play(halves: dict[str, dict]) -> float:
    """The number of possession switches per minute of ball in play of a match ({half: fields} of match_halves),
    counted between the known labels (1 or 2) of the frames in play."""
    switches = frames = 0
    for fields in halves.values():
        active = fields["active"].astype(bool)
        known = fields["possession"][active]
        known = known[known > 0]
        switches += int((known[1:] != known[:-1]).sum())
        frames += int(active.sum())
    return switches / (frames / fm.FPS / 60)


def fast_paced(extra: list[str], ours: list[str], data_folder=DATA_FOLDER, cache=CACHE) -> list[str]:
    """The games of `extra` with at least as many switches per minute in play as the slowest match of `ours`."""
    pace = {match: switches_per_minute_in_play(match_halves(match, data_folder, cache)) for match in ours + extra}
    slowest = min(pace[match] for match in ours)
    kept = [match for match in extra if pace[match] >= slowest]
    extra_paces = [pace[match] for match in extra]
    print(
        f"fast-paced extra: {len(kept)} of {len(extra)} games at {slowest:.2f} switches per minute in play or more "
        f"(ours {slowest:.2f}-{max(pace[match] for match in ours):.2f}, "
        f"the extra games {min(extra_paces):.2f}-{max(extra_paces):.2f})",
        flush=True,
    )
    return kept


def run(args: argparse.Namespace) -> None:
    extra = extra_matches(args)
    if args.fast_paced_extra:
        extra = fast_paced(extra, matches(args), args.data_folder, args.cache)
    found = matches(args) + extra
    table, futures = training_table(found, args.data_folder, args.cache, args.overwrite)
    print(f"training table: {len(table)} cutoffs, {int(table['graders'].sum())} of them grader's windows", flush=True)
    if not args.skip_scoring:
        args.out.mkdir(parents=True, exist_ok=True)
        save(summaries(leave_one_match_out(table, futures, args.cache)), args.out, PRINTED)
    weights_file = save_weights(table, args.weights)
    held_out = held_out_scores(weights_file, args.data_folder, args.cache)
    if held_out is not None:
        print(f"\nThe grader's held-out match, never trained on (printed only, not saved):")
        print(held_out.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())
