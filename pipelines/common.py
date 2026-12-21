"""Command-line arguments and output shared by the pipelines."""

import argparse
from pathlib import Path

import pandas as pd

from data_loading import pff
from data_loading.util import DATA_FOLDER, match_ids
from pipelines.match_tables import CACHE

EXTRA_SOURCES = {"pff": pff.game_ids}  # outside data: {name: its match IDs in a folder}


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """The matches, the folder of their XML files and the cache of their tables."""
    parser.add_argument(
        "--data-folder",
        default=DATA_FOLDER,
        help=f"folder with the matches' XML files, downloaded if missing (default {DATA_FOLDER})",
    )
    parser.add_argument("--matches", nargs="+", help="match IDs (default: every complete match in the data folder)")
    parser.add_argument("--cache", type=Path, default=CACHE, help=f"folder for the per-match tables (default {CACHE})")
    parser.add_argument("--overwrite", action="store_true", help="recompute the cached per-match tables")


def add_common_arguments(parser: argparse.ArgumentParser, out: Path) -> None:
    """The data arguments and the pipeline's output folder."""
    add_data_arguments(parser)
    parser.add_argument("--out", type=Path, default=out, help=f"folder for the tables and figures (default {out})")


def add_extra_argument(parser: argparse.ArgumentParser) -> None:
    """--extra: outside data to train on as well as our matches."""
    parser.add_argument(
        "--extra",
        nargs="+",
        default=[],
        choices=list(EXTRA_SOURCES),
        help="outside data to train on as well (pff: the PFF FC World Cup 2022 games in <data folder>/pff, from "
        "`python3 main.py download-pff`); the scores stay on our matches",
    )


def matches(args: argparse.Namespace) -> list[str]:
    """The match IDs to analyse: --matches, or every complete match in the data folder but the grader's held-out ones
    (in its held-out folder, data_loading.util.HELD_OUT_FOLDER), which --matches may not name either."""
    found = args.matches or match_ids(args.data_folder)
    if not found:
        raise SystemExit(f"no matches in {args.data_folder}: run `python3 main.py download` or pass --matches")
    held_out = held_out_matches(args.data_folder)
    named = [match for match in found if match.upper().removeprefix("DFL-MAT-") in held_out]
    if named:
        raise SystemExit(f"{', '.join(named)}: the grader's held-out match, never trained on (see AGENTS.md)")
    return found


def held_out_matches(data_folder) -> list[str]:
    """IDs without "DFL-MAT-" of the grader's held-out matches in `data_folder`, scored only."""
    return [match.removeprefix("DFL-MAT-") for match in match_ids(data_folder, held_out=True)]


def extra_matches(args: argparse.Namespace) -> list[str]:
    """The match IDs of the outside data named by --extra, found in the data folder."""
    found = []
    for source in args.extra:
        ids = EXTRA_SOURCES[source](Path(args.data_folder) / source)
        if not ids:
            raise SystemExit(f"--extra {source}: no games in {Path(args.data_folder) / source}")
        found += ids
    return found


def save(results: dict[str, pd.DataFrame], out: Path, printed: tuple[str, ...], digits: int = 3) -> None:
    """Write every table to out/<name>.csv and print the `printed` ones, rounded to `digits`."""
    for name, table in results.items():
        table.to_csv(out / f"{name}.csv", index=False)
    for name in printed:
        print(f"\n{name}:\n{results[name].round(digits).to_string(index=False)}")
    print(f"\nTables and figures in {out}")
