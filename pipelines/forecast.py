"""The control model, the graph stack (pitch_control_forecast), scored as forecast_specifications.md scores it: the
mean absolute error, in percentage points, of the home and away control in four bands of the 40 s after a cutoff.
"hold" (the control at the cutoff, kept) is the reference.

Three sets of cutoffs:
- "in play": leave one match out, every 5 s from 60 s into each half with the ball in play at the cutoff, as in
  archived_experiments/pitch_control_forecast/spec_fields_forecasting.ipynb;
- "uninterrupted": leave one match out, every 5 s with the ball in play over the 40 s before and the 40 s after the
  cutoff, as in the public windows;
- "public windows": the windows of the public data (task 2), with the models trained on every match but its own.

Then the graph stack is fitted on all the matches and its weights saved to the --weights folder (default
pitch_control_forecast/weights/), where pipelines.submission copies them from; --skip-scoring does only that. Last, if
the data folder holds the grader's held-out match (data_loading.util.HELD_OUT_FOLDER), the saved model and hold are
scored on its grader's windows (those of task 1) and the scores printed; it is never trained on.

--extra pff trains on the PFF FC World Cup 2022 games as well (data_loading.pff); only our DFL matches are held out
and scored, here and in the graph stack's own cross-fitting (its stack and blend weights learn from our matches'
forecasts; the PFF games are always in its base models' training). The control of every half and the graph networks are cached in --cache, written so that a crash or a power
cut cannot leave a broken file: run the same command again and it carries on from there.

Example (from the repository root):
    python3 -m pipelines.forecast --public-data ../public_data
"""

import argparse
import json
from itertools import combinations
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd

from data_loading import pff
from data_loading.match import read_match
from data_loading.util import DATA_FOLDER, Progress, write_atomically
from pipelines.common import add_common_arguments, add_extra_argument, extra_matches, held_out_matches, matches, save
from pipelines.match_tables import CACHE, MODEL, prepare_match
from pipelines.possession import graders_cutoffs
from pipelines.possession_data import match_halves
from pitch_control_forecast import graph_stack
from pitch_control_forecast.fields import (
    FORECAST_FRAMES,
    FRAMERATE,
    PER_FRAME_FIELDS,
    current_control,
    history,
    home_control,
    training_cutoffs,
)

OUT = Path("outputs") / "forecast"
PUBLIC_DATA = Path("..") / "public_data"
WEIGHTS_FOLDER = Path("pitch_control_forecast") / "weights"
EVERY_S = 5
BANDS = {"0-10 s": (0, 250), "10-20 s": (250, 500), "20-30 s": (500, 750), "30-40 s": (750, 1000)}  # forecast rows
MODELS = {"graph stack": graph_stack.ControlModel}  # slow: trains graph networks (cached in outputs/cache/)
CUTOFF_SETS = ("in play", "uninterrupted")
PRINTED = ("band_errors", "matches_won", "public_windows")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser, OUT)
    add_extra_argument(parser)
    parser.add_argument(
        "--public-data",
        type=Path,
        default=PUBLIC_DATA,
        help=f"folder of the public data (manifest.json, the halves and reference/); skipped if missing "
        f"(default {PUBLIC_DATA})",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS_FOLDER,
        help=f"the folder the weights are saved to (default {WEIGHTS_FOLDER})",
    )
    parser.add_argument("--skip-scoring", action="store_true", help="only fit the models on all matches and save them")


def match_fields(
    match: str, data_folder: PathLike = DATA_FOLDER, cache: PathLike = CACHE, overwrite: bool = False
) -> dict[str, dict]:
    """{half: fields} of one match in the spec's format, as far as the models read it: home and away (frames, players,
    2) and ball (frames, 2) positions as DFL gives them (not turned), possession (1 home, 2 away, 0 unknown), active (ball in play),
    control (frames, 2) home and away Voronoi control, and pitch_bounds. A PFF game ("PFF-...") has PFF's positions
    (kit_fields). The control is computed once and cached (again with `overwrite`)."""
    if match.startswith(pff.PREFIX):
        return with_control(f"kit_{match}", kit_fields(match, data_folder, cache), cache, overwrite)
    match_data, positions, _, _ = prepare_match(match, MODEL, data_folder)
    pitch = match_data.pitch
    halves = {}
    for half, teams in positions.items():
        possession = np.nan_to_num(match_data.possession[half].code).astype(np.int8)
        halves[half] = {
            "home": teams["Home"].xy.reshape(len(teams["Home"]), -1, 2),
            "away": teams["Away"].xy.reshape(len(teams["Away"]), -1, 2),
            "ball": teams["Ball"].xy.reshape(len(teams["Ball"]), 2),
            "possession": np.where(np.isin(possession, (1, 2)), possession, 0).astype(np.int8),
            "active": match_data.ballstatus[half].code == 1,
            "framerate": FRAMERATE,
            "pitch_bounds": np.array([*pitch.xlim, *pitch.ylim], dtype=float),
        }
    return with_control(match, halves, cache, overwrite)


def kit_fields(match: str, data_folder: PathLike = DATA_FOLDER, cache: PathLike = CACHE) -> dict[str, dict]:
    """{half: fields} of match_fields but control, from the kit's format (pipelines.possession_data): the raw
    positions, as the grader sends them; a DFL match's pitch_bounds from its match information."""
    halves = match_halves(match, data_folder, cache)
    if not match.startswith(pff.PREFIX):
        pitch = read_match(match, data_folder).pitch
        for fields in halves.values():
            fields["pitch_bounds"] = np.array([*pitch.xlim, *pitch.ylim], dtype=float)
    kept = ("home", "away", "ball", "possession", "active", "pitch_bounds")
    return {half: {name: fields[name] for name in kept} | {"framerate": FRAMERATE} for half, fields in halves.items()}


def with_control(key: str, halves: dict[str, dict], cache: PathLike, overwrite: bool = False) -> dict[str, dict]:
    """`halves` with control (frames, 2), the home and away Voronoi control, cached in `cache` under `key` (the
    match, "kit_<match>" for kit_fields' positions; computed again with `overwrite`)."""
    for half, fields in halves.items():
        cached = Path(cache) / f"forecast_control_{key}_{half}.npy"
        if cached.exists() and not overwrite:
            home_share = np.load(cached)
        else:
            home_share = home_control(fields["home"], fields["away"], fields["pitch_bounds"])
            write_atomically(cached, lambda file: np.save(file, home_share))
        fields["control"] = np.column_stack([home_share, 1 - home_share])
    return halves


def hold(tracking: dict) -> np.ndarray:
    """(1000, 2) the control at the cutoff, at every forecast frame."""
    home = np.full(FORECAST_FRAMES, current_control(tracking["control"]))
    return np.column_stack([home, 1 - home])


def trained_forecasters(training_halves: dict[tuple[str, str], dict]) -> dict:
    """{name: predict} of hold and every model of MODELS, fitted on the halves (fitted_model)."""
    forecasters = {"hold": hold}
    for name, model_class in MODELS.items():
        forecasters[name] = fitted_model(model_class, training_halves, f"{name} fit").predict
    return forecasters


def fitted_model(model_class, halves: dict[tuple[str, str], dict], name: str):
    """A `model_class` fitted on `halves` ({(match, half): fields}), whose cross-fitting holds out our DFL matches
    only: the PFF games are always trained on. Prints the matches held out, with the time left, as `name`."""
    matches = list(dict.fromkeys(match for match, _ in halves))
    cross_fitted = [not match.startswith(pff.PREFIX) for match in matches]
    progress = Progress(f"{name}: matches held out", sum(cross_fitted))
    return model_class().fit(list(halves.values()), progress, cross_fitted)


def band_errors(forecast: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """The spec's control MAE (pp) of one window in every band, from (1000, 2) home and away controls."""
    errors = 100 * np.abs(forecast - actual).mean(axis=1)
    return {band: float(np.nanmean(errors[first:last])) for band, (first, last) in BANDS.items()}


def uninterrupted_cutoffs(fields: dict, every_s: int) -> np.ndarray:
    """Cutoff frames every `every_s` s of a half with the ball in play over the FORECAST_FRAMES up to the cutoff and
    the FORECAST_FRAMES after it."""
    in_play_before = np.r_[0, np.cumsum(fields["active"])]  # in_play_before[i]: frames in play before frame i
    frames = np.arange(0, len(fields["active"]) - FORECAST_FRAMES, every_s * FRAMERATE)
    frames = frames[frames >= FORECAST_FRAMES - 1]
    before = in_play_before[frames + 1] - in_play_before[frames + 1 - FORECAST_FRAMES] == FORECAST_FRAMES
    after = in_play_before[frames + 1 + FORECAST_FRAMES] - in_play_before[frames + 1] == FORECAST_FRAMES
    return frames[before & after]


def leave_one_match_out(halves: dict[tuple[str, str], dict]) -> pd.DataFrame:
    """One row per held-out cutoff (of either set) and forecaster: its band errors and the sets it belongs to. Each
    DFL match is held out in turn; the PFF games are only trained on."""
    rows = []
    tested = [match for match in dict.fromkeys(match for match, _ in halves) if not match.startswith(pff.PREFIX)]
    progress = Progress("held-out matches", len(tested))
    for test_match in tested:
        forecasters = trained_forecasters({key: fields for key, fields in halves.items() if key[0] != test_match})
        for (match, half), fields in halves.items():
            if match != test_match:
                continue
            sets = {
                "in play": training_cutoffs(fields, EVERY_S),
                "uninterrupted": uninterrupted_cutoffs(fields, EVERY_S),
            }
            for cutoff in np.union1d(*sets.values()):
                actual = fields["control"][cutoff + 1 : cutoff + 1 + FORECAST_FRAMES]
                for name, predict in forecasters.items():
                    row = {"match": match, "half": half, "cutoff": cutoff, "model": name}
                    row |= {cutoff_set: cutoff in cutoffs for cutoff_set, cutoffs in sets.items()}
                    rows.append(row | band_errors(predict(history(fields, cutoff)), actual))
        progress.step(f"{test_match} held out")
    return pd.DataFrame(rows)


def summaries(errors: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The band errors of every set of cutoffs and forecaster, pooled and by held-out match, and in how many
    held-out matches each model beats hold and each other model."""
    pooled, by_match = [], []
    for cutoff_set in CUTOFF_SETS:
        chosen = errors[errors[cutoff_set]]
        pooled.append(chosen.groupby("model", sort=False)[list(BANDS)].mean().assign(cutoffs=cutoff_set))
        pooled[-1]["windows"] = chosen.groupby("model", sort=False).size()
        by_match.append(chosen.groupby(["model", "match"], sort=False)[list(BANDS)].mean().assign(cutoffs=cutoff_set))
    pooled, by_match = pd.concat(pooled).reset_index(), pd.concat(by_match).reset_index()
    by_model = {name: table.set_index(["cutoffs", "match"])[list(BANDS)] for name, table in by_match.groupby("model")}
    won = []
    for first, second in combinations([*MODELS, "hold"], 2):
        pair = (by_model[first] < by_model[second]).groupby("cutoffs").sum().reset_index()
        pair.insert(1, "comparison", f"held-out matches where {first} beats {second}")
        won.append(pair)
    won = pd.concat(won)
    return {"band_errors": pooled, "band_errors_by_match": by_match, "matches_won": won}


def public_windows(folder: Path, halves: dict[tuple[str, str], dict]) -> pd.DataFrame:
    """The band errors of every forecaster on the public windows (task 2), pooled per half and over both, with the
    models trained on all our matches but the public one."""
    manifest = json.loads((folder / "manifest.json").read_text())
    public_match = next(match for match, _ in halves if match.endswith(manifest["match_id"]))
    forecasters = trained_forecasters({key: fields for key, fields in halves.items() if key[0] != public_match})
    rows = []
    for half in manifest["halves"]:
        data = np.load(folder / f"{half}.npz", allow_pickle=False)
        fields = {name: data[name] for name in (*PER_FRAME_FIELDS, "pitch_bounds", "framerate")}
        reference = np.load(folder / "reference" / f"task2_{half}.npz", allow_pickle=False)
        targets = dict(zip(reference["sample_ids"], reference["target"]))
        for window in manifest["windows"]["task2"]:
            if window["half"] != half:
                continue
            past = history(fields, window["cutoff_index"])
            for name, predict in forecasters.items():
                rows.append({"half": half, "model": name} | band_errors(predict(past), targets[window["id"]]))
    errors = pd.DataFrame(rows)
    per_half = errors.groupby(["half", "model"], sort=False)[list(BANDS)].mean()
    per_half["windows"] = errors.groupby(["half", "model"], sort=False).size()
    both = errors.groupby("model", sort=False)[list(BANDS)].mean().assign(half="both")
    both["windows"] = errors.groupby("model", sort=False).size()
    return pd.concat([both.reset_index(), per_half.reset_index()])[["half", "model", *BANDS, "windows"]]


def held_out_errors(weights: Path, data_folder: PathLike = DATA_FOLDER, cache: PathLike = CACHE) -> pd.DataFrame | None:
    """The band errors of hold and of every model of MODELS saved in `weights` on the grader's windows (those of task
    1, pipelines.possession.graders_cutoffs) of each held-out match in `data_folder` (never trained on), from the raw
    positions as the grader sends them; None if there is none."""
    held_out = held_out_matches(data_folder)
    if not held_out:
        return None
    forecasters = {"hold": hold} | {name: model_class(weights).predict for name, model_class in MODELS.items()}
    rows = []
    for match in held_out:
        for half, fields in with_control(f"kit_{match}", kit_fields(match, data_folder, cache), cache).items():
            for cutoff in graders_cutoffs(fields["active"]):
                actual = fields["control"][cutoff + 1 : cutoff + 1 + FORECAST_FRAMES]
                for name, predict in forecasters.items():
                    rows.append({"match": match, "model": name} | band_errors(predict(history(fields, cutoff)), actual))
    errors = pd.DataFrame(rows)
    pooled = errors.groupby(["match", "model"], sort=False)[list(BANDS)].mean()
    pooled["windows"] = errors.groupby(["match", "model"], sort=False).size()
    return pooled.reset_index()


def save_weights(halves: dict[tuple[str, str], dict], folder: Path) -> None:
    """Fit every model of MODELS on all the halves and save its weights, with the matches it was trained on, in
    `folder`."""
    trained_on = list(dict.fromkeys(match for match, _ in halves))
    for name, model_class in MODELS.items():
        fitted_model(model_class, halves, f"{name} fit on all matches").save(folder, trained_on)
        print(f"{name}: fitted on {len(halves)} halves, saved to {folder}", flush=True)


def run(args: argparse.Namespace) -> None:
    found = extra_matches(args) + matches(args)  # ours last: the graph networks stop on the last match's second half
    halves = {}
    progress = Progress("fields of matches", len(found))
    for match in found:
        for half, fields in match_fields(match, args.data_folder, args.cache, args.overwrite).items():
            halves[match, half] = fields
        progress.step(match)
    if not args.skip_scoring:
        args.out.mkdir(parents=True, exist_ok=True)
        results = summaries(leave_one_match_out(halves))
        if args.public_data.exists():
            results["public_windows"] = public_windows(args.public_data, halves)
        save(results, args.out, tuple(name for name in PRINTED if name in results), digits=2)
    save_weights(halves, args.weights)
    held_out = held_out_errors(args.weights, args.data_folder, args.cache)
    if held_out is not None:
        print("\nThe grader's held-out match, never trained on (printed only, not saved):")
        print(held_out.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())
