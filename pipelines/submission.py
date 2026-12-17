"""Pack the submission folder and zip it, after checking it with the course's starting kit.

Every entry file the grader loads is copied from the source of the chosen model, together with the helper files
listed for that model in MODELS, at their paths relative to the repository root, and its weight files, at the top level
of the folder as in the starting kit's example. A requirements.txt lists the packages they import. The folder is then checked: only allowed kinds of files and no absolute paths, then the starting
kit's own ingestion and scoring on the public match, run from a copy so that nothing outside it can be imported. It is
zipped only if every check passes and all three entry files have a model. Entry files without a model get the starting
kit's example for the check only. TRAINING_RECORD lists the matches each packed model was trained on, as its weights
record them, to tell the graders which data, outside data included, the models learnt from.

The public match (J03WMX) is one of the six matches our weights were fitted on, so its scores are in-sample.

Example (from the repository root):
    python3 main.py submission --forecast logistic --control graph_stack --event logistic
"""

import argparse
import ast
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

OUT = Path("submission")
STARTING_KIT = Path("..") / "starting_kit"
PUBLIC_DATA = Path("..") / "public_data"
CONTROL_HELPERS = [
    "pitch_control_forecast/__init__.py",
    "pitch_control_forecast/fields.py",
    "kinematics/__init__.py",
    "kinematics/kinematics.py",
    "pitch_control/__init__.py",
    "pitch_control/pitch_control_models.py",
]
MODELS = {  # entry file the grader loads -> {model: (its source, its helper files, its weight files)}
    "forecast_model.py": {
        "logistic": ("possession_forecast/forecast_model.py", [], ["possession_forecast/forecast_weights.npz"]),
    },
    "control_model.py": {
        "graph_stack": (
            "pitch_control_forecast/graph_stack.py",
            [
                *CONTROL_HELPERS,
                "pitch_control_forecast/lqr.py",
                "pitch_control_forecast/ridge.py",
                "pitch_control_forecast/positions.py",
                "pitch_control_forecast/second_stage.py",
                "pitch_control_forecast/tactical_features.py",
                "pitch_control_forecast/graph_features.py",
                "pitch_control_forecast/graph_network.py",
                "possession_forecast/forecast_model.py",
            ],
            [
                "pitch_control_forecast/weights/graph_stack.npz",
                "possession_forecast/forecast_weights.npz",
            ],
        ),
    },
    "event_model.py": {
        "logistic": ("shot_prediction/event_model.py", [], ["shot_prediction/shot_model_numpy.npz"]),
    },
}
OPTIONS = {"forecast_model.py": "forecast", "control_model.py": "control", "event_model.py": "event"}
TRAINED_ON = {  # entry file -> {model: (its weight file, the key of the matches it was trained on)}
    "forecast_model.py": {"logistic": ("possession_forecast/forecast_weights.npz", "trained_on")},
    "control_model.py": {"graph_stack": ("pitch_control_forecast/weights/graph_stack.npz", "trained_on")},
    "event_model.py": {"logistic": ("shot_prediction/shot_model_numpy.npz", "trained_on")},
}
TASKS = {"forecast_model.py": "task 1", "control_model.py": "task 2", "event_model.py": "task 3"}
SOURCES = {  # match ID prefix -> where those matches come from
    "DFL-MAT-": "DFL Bundesliga matches (IDSSE, the course's data)",
    "PFF-": "PFF FC FIFA World Cup 2022 games (Gradient Sports), outside data",
}
TRAINING_RECORD = "match_used_for_training.txt"
SCORES = {  # the starting kit's scores of each entry file
    "forecast_model.py": ("macro_f1", "switch_count_mae"),
    "control_model.py": ("control_mae_0_10", "control_mae_10_20", "control_mae_20_30", "control_mae_30_40"),
    "event_model.py": ("shot_points", "foul_points"),
}
ALLOWED_SUFFIXES = {".py", ".json", ".pkl", ".npz", ".txt"}
TEXT_SUFFIXES = {".py", ".json", ".txt"}
ABSOLUTE_PATHS = ("/Users/", "/home/", ":\\Users\\")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    for entry, option in OPTIONS.items():
        listed = ", ".join(MODELS[entry]) or "none listed yet"
        parser.add_argument(f"--{option}", choices=list(MODELS[entry]), help=f"the model packed as {entry}: {listed}")
    parser.add_argument(
        "--out", type=Path, default=OUT, help=f"the submission folder; the zip goes next to it (default {OUT})"
    )
    parser.add_argument(
        "--starting-kit", type=Path, default=STARTING_KIT, help=f"the course's starting kit (default {STARTING_KIT})"
    )
    parser.add_argument(
        "--public-data", type=Path, default=PUBLIC_DATA, help=f"the public match's data (default {PUBLIC_DATA})"
    )


def build(folder: Path, chosen: dict[str, str | None]) -> None:
    """Copy into a fresh `folder`, for every entry file with a chosen model, the model's source under the entry's name,
    its helper files at their paths and its weight files at the top level. An existing `folder` is replaced only if it
    holds an entry file."""
    picked = [MODELS[entry][model] for entry, model in chosen.items() if model is not None]
    sources = {}  # name at the top level -> the repository files that would go there
    for _, _, weights in picked:
        for file in weights:
            sources.setdefault(Path(file).name, set()).add(file)
    clashes = sorted(name for name, files in sources.items() if len(files) > 1)
    if clashes:
        raise SystemExit(f"different weight files with the same name at the top level: {', '.join(clashes)}")
    if folder.exists():
        if (folder / ".git").exists() or not any((folder / entry).is_file() for entry in MODELS):
            raise SystemExit(f"{folder} exists and is not a submission folder: left as it is")
        shutil.rmtree(folder)
    for entry, model in chosen.items():
        if model is not None:
            source, helpers, weights = MODELS[entry][model]
            for file in helpers:
                copy(Path(file), folder / file)
            for file in weights:
                copy(Path(file), folder / Path(file).name)
            copy(Path(source), folder / entry)


def copy(source: Path, target: Path) -> None:
    """Copy a file of the repository, creating the target's folders."""
    if not source.is_file():
        raise SystemExit(f"{source} not found (weights: run their training first, e.g. python3 main.py forecast)")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def third_party_imports(folder: Path) -> set[str]:
    """Top-level names of the modules that the .py files of `folder` import and that are neither in the standard
    library nor in `folder`."""
    local = {path.stem for path in folder.iterdir()}
    names = set()
    for path in folder.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module.split(".")[0])
    return names - set(sys.stdlib_module_names) - local


def requirements(imports: set[str]) -> list[str]:
    """`name==version` of the installed distributions that provide the modules `imports`."""
    providers = importlib.metadata.packages_distributions()
    missing = sorted(imports - set(providers))
    if missing:
        raise SystemExit(f"not installed, so no version to pin: {', '.join(missing)}")
    names = sorted({name for module in imports for name in providers[module]}, key=str.lower)
    return [f"{name}=={importlib.metadata.version(name)}" for name in names]


def content_problems(folder: Path) -> list[str]:
    """What the grader must not receive: compiled files, files other than ALLOWED_SUFFIXES, and absolute paths in the
    text files."""
    problems = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_dir():
            if path.name == "__pycache__":
                problems.append(f"{relative}: compiled files")
        elif path.suffix not in ALLOWED_SUFFIXES:
            problems.append(f"{relative}: not one of {sorted(ALLOWED_SUFFIXES)}")
        elif path.suffix in TEXT_SUFFIXES and any(marker in path.read_text() for marker in ABSOLUTE_PATHS):
            problems.append(f"{relative}: an absolute path")
    return problems


def kit_scores(folder: Path, kit: Path, public_data: Path) -> dict:
    """The scores of the starting kit's own ingestion and scoring on the public match, run on a copy of `folder` from a
    temporary folder, without PYTHONPATH, so that only the copy can be imported. Entry files missing from `folder` are
    filled in with the kit's example submission."""
    kit, public_data = kit.resolve(), public_data.resolve()
    with tempfile.TemporaryDirectory() as scratch:
        submission = Path(scratch) / "submission"
        shutil.copytree(folder, submission)
        if any(not (submission / entry).is_file() for entry in MODELS):
            for example in (kit / "submission").iterdir():
                if not (submission / example.name).exists():
                    shutil.copy2(example, submission / example.name)
        environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        command = [sys.executable, str(kit / "student.py"), "evaluate", "--data", str(public_data)]
        command += ["--submission", str(submission), "--out", str(Path(scratch) / "results")]
        try:
            subprocess.run(command, cwd=scratch, env=environment | {"PYTHONDONTWRITEBYTECODE": "1"}, check=True)
        except subprocess.CalledProcessError:
            raise SystemExit("the starting kit's check failed (see above): not zipped")
        return json.loads((Path(scratch) / "results" / "scores" / "scores.json").read_text())


def trained_on(record: tuple[str, str]) -> list[str]:
    """The sorted IDs of the matches a model was trained on, from its record (TRAINED_ON), DFL's with "DFL-MAT-"."""
    path, key = record
    with np.load(path, allow_pickle=False) as saved:
        matches = saved[key].tolist() if key in saved.files else []
    if not matches:
        raise SystemExit(f"{path} does not record the matches it was trained on ({key}): train it again")
    return sorted(match if match.startswith(tuple(SOURCES)) else f"DFL-MAT-{match}" for match in matches)


def training_record(chosen: dict[str, str | None]) -> str:
    """The text of TRAINING_RECORD: the sources of the matches, then, for every entry file with a chosen model, the
    matches that model was trained on."""
    trained = {entry: trained_on(TRAINED_ON[entry][model]) for entry, model in chosen.items() if model is not None}
    used = [
        prefix
        for prefix in SOURCES
        if any(match.startswith(prefix) for matches in trained.values() for match in matches)
    ]
    lines = ["The matches each model of this submission was trained on.", ""]
    lines += [f"{prefix}...: {SOURCES[prefix]}" for prefix in used]
    for entry, matches in trained.items():
        lines += ["", f"{entry} ({TASKS[entry]}, {chosen[entry]}): {len(matches)} matches", *matches]
    return "\n".join(lines) + "\n"


def megabytes(paths: list[Path]) -> float:
    """The total size of the files among `paths`, in MB."""
    return sum(path.stat().st_size for path in paths if path.is_file()) / 1e6


def run(args: argparse.Namespace) -> None:
    chosen = {entry: getattr(args, option) for entry, option in OPTIONS.items()}
    if not any(chosen.values()):
        raise SystemExit(f"choose at least one model: {', '.join('--' + option for option in OPTIONS.values())}")
    archive = args.out.with_suffix(".zip")
    archive.unlink(missing_ok=True)  # no zip from an earlier run is left if a check fails
    build(args.out, chosen)
    packages = requirements(third_party_imports(args.out))
    header = (
        f"# Python {platform.python_version()}; the packages the submission imports, as installed when it was packed"
    )
    (args.out / "requirements.txt").write_text("\n".join([header, *packages]) + "\n")
    (args.out / TRAINING_RECORD).write_text(training_record(chosen))
    print(
        f"packed {args.out}/ ({megabytes(list(args.out.rglob('*'))):.1f} MB); requirements: {', '.join(packages)}",
        flush=True,
    )
    problems = content_problems(args.out)
    if problems:
        raise SystemExit("not zipped:\n" + "\n".join(problems))
    scores = kit_scores(args.out, args.starting_kit, args.public_data)
    for entry, model in chosen.items():
        if model is not None:
            print(f"{entry} ({model}): " + ", ".join(f"{key} {scores[key]:.2f}" for key in SCORES[entry]))
    missing = [entry for entry, model in chosen.items() if model is None]
    if missing:
        print(f"not zipped: no model for {', '.join(missing)} (the starting kit's example stood in for the check)")
        return
    package = [sys.executable, str(args.starting_kit.resolve() / "student.py"), "package"]
    subprocess.run([*package, "--submission", str(args.out), "--out", str(archive)], check=True)
    print(f"{archive}: {megabytes([archive]):.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    run(parser.parse_args())
