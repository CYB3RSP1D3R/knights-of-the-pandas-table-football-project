"""Command-line arguments and output shared by the pipelines."""

import argparse
from pathlib import Path

import pandas as pd

from data_loading.util import DATA_FOLDER, match_ids
from pipelines.match_tables import CACHE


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


def matches(args: argparse.Namespace) -> list[str]:
    """The match IDs to analyse: --matches, or every complete match in the data folder."""
    found = args.matches or match_ids(args.data_folder)
    if not found:
        raise SystemExit(f"no matches in {args.data_folder}: run `python3 main.py download` or pass --matches")
    return found


def save(results: dict[str, pd.DataFrame], out: Path, printed: tuple[str, ...], digits: int = 3) -> None:
    """Write every table to out/<name>.csv and print the `printed` ones, rounded to `digits`."""
    for name, table in results.items():
        table.to_csv(out / f"{name}.csv", index=False)
    for name in printed:
        print(f"\n{name}:\n{results[name].round(digits).to_string(index=False)}")
    print(f"\nTables and figures in {out}")
