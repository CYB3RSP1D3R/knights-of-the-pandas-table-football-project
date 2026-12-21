"""One entry point for the project's pipelines. Run from the repository root:

    python3 main.py download             # the matches' XML files from the team's Drive folder -> data_matches/
    python3 main.py download-pff --url <link>  # PFF FC's World Cup 2022 games -> data_matches/pff/ (resumable)
    python3 main.py tables               # every per-match table the pipelines use (slow, cached)
    python3 main.py baseline             # the baseline                           -> outputs/baseline/
    python3 main.py model --window 15    # the model                              -> outputs/model/
    python3 main.py comparison           # the model against the baseline         -> outputs/comparison/
    python3 main.py evaluation           # the pitch-control models evaluated     -> outputs/evaluation/
    python3 main.py forecast             # the graph stack scored and saved       -> outputs/forecast/
                                         #   (its weights -> pitch_control_forecast/weights/)
    python3 main.py all                  # download, then the five pipelines, in this order
    python3 main.py possession           # the possession model scored and saved  -> outputs/possession/
                                         #   (its weights -> possession_forecast/forecast_weights.npz)
    python3 main.py possession --extra pff  # the same, trained on the PFF games as well
    python3 main.py shots                # the shot model scored and saved        -> outputs/shots/
                                         #   (its weights -> shot_prediction/shot_model_numpy.npz)
    python3 main.py submission --control graph_stack  # checked and zipped -> submission/, submission.zip

Every command has the options of its module (python3 main.py model --help); the modules also run on their own,
e.g. python3 -m pipelines.model.
"""

import argparse
import sys

from data_loading import pff
from data_loading.load_full_dataset import extract_full_dataset
from data_loading.util import DATA_FOLDER, DRIVE_FOLDER_URL
from pipelines import baseline, comparison, evaluation, forecast, model, possession, shots, submission
from pipelines.common import add_data_arguments, matches
from pipelines.match_tables import load_tables, sanity_report

PIPELINES = {
    "baseline": baseline,
    "model": model,
    "comparison": comparison,
    "evaluation": evaluation,
    "forecast": forecast,
}


def _shared_argv(args: argparse.Namespace) -> list[str]:
    argv = ["--data-folder", str(args.data_folder), "--cache", str(args.cache)]
    argv += ["--matches", *args.matches] if args.matches else []
    return argv + (["--overwrite"] if args.overwrite else [])


def _module_args(module, argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    module.add_arguments(parser)
    return parser.parse_args(argv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download the matches' XML files")
    download.add_argument("-o", "--output-dir", default=DATA_FOLDER, help=f"(default {DATA_FOLDER})")
    pff_download = commands.add_parser(
        "download-pff", help="download PFF FC's World Cup 2022 games (data_loading/pff.py)"
    )
    pff_download.add_argument("--url", required=True, help="the Drive folder link PFF sends after signing up")
    pff_download.add_argument("-o", "--output-dir", default=pff.FOLDER, help=f"(default {pff.FOLDER})")
    add_data_arguments(commands.add_parser("tables", help="compute every per-match table the pipelines use"))
    for name, module in PIPELINES.items():
        command = commands.add_parser(
            name,
            help=module.__doc__.splitlines()[0],
            description=module.__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        module.add_arguments(command)
    add_data_arguments(commands.add_parser("all", help="download, then run the five pipelines"))
    pack = commands.add_parser(
        "submission",
        help=submission.__doc__.splitlines()[0],
        description=submission.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    submission.add_arguments(pack)
    train = commands.add_parser(
        "possession",
        help=possession.__doc__.splitlines()[0],
        description=possession.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    possession.add_arguments(train)
    shot_training = commands.add_parser(
        "shots",
        help=shots.__doc__.splitlines()[0],
        description=shots.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    shots.add_arguments(shot_training)
    args = parser.parse_args()

    if args.command == "download":
        extract_full_dataset(DRIVE_FOLDER_URL, args.output_dir)
    elif args.command == "download-pff":
        pff.download(args.url, args.output_dir)
    elif args.command == "tables":
        found = matches(args)
        for config in evaluation.CONFIGS:
            tables = load_tables(found, config, args.data_folder, args.cache, args.overwrite)
            print(f"\n########## {config.name} ##########\n{sanity_report(tables)}", flush=True)
    elif args.command == "all":
        extract_full_dataset(DRIVE_FOLDER_URL, args.data_folder)
        for name, module in PIPELINES.items():  # --overwrite recomputes each table once, for the first that needs it
            print(f"\n########## {name} ##########", flush=True)
            module.run(_module_args(module, _shared_argv(args)))
    elif args.command == "submission":
        submission.run(args)
    elif args.command == "possession":
        possession.run(args)
    elif args.command == "shots":
        shots.run(args)
    else:
        PIPELINES[args.command].run(args)


if __name__ == "__main__":
    sys.exit(main())
