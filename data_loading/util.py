import os
import re
import time
from pathlib import Path
from typing import BinaryIO, Callable

import gdown

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1eXoKkYhfr1de2nLGrvAXKmycJ2Cb1Hga"  # the team's six matches
DATA_FOLDER = "data_matches"  # default local folder for the downloaded XML files
KINDS = ("matchinformation", "positions_raw", "events_raw")  # the three DFL files of a match
HELD_OUT_FOLDER = (
    "test_match"  # subfolder of the data folder with the grader's held-out match: scored, never trained on
)
COPY_PREFIX = "copy of "  # Drive names shared copies "Copy of <name>"
PathLike = str | os.PathLike


def xml(kind: str, match: str, data_folder: PathLike) -> str:
    """Path of the `kind` file (one of KINDS) of `match` (e.g. "J03WPY" or "DFL-MAT-J03WPY") in `data_folder`."""
    for folder, _, names in os.walk(data_folder):
        for name in names:
            if match in name and kind in name:
                return os.path.join(folder, name)
    raise FileNotFoundError(f"No {kind} file for {match} in {data_folder}")


def match_ids(data_folder: PathLike, held_out: bool = False) -> list[str]:
    """Sorted IDs ("DFL-MAT-...") of the matches in `data_folder` that have all three files: those outside its
    HELD_OUT_FOLDER (the default, the matches to train on) or, with `held_out`, those inside it."""
    found = {}
    for folder, _, names in os.walk(data_folder):
        if (Path(folder).relative_to(data_folder).parts[:1] == (HELD_OUT_FOLDER,)) != held_out:
            continue
        for name in names:
            m = re.search(r"DFL-MAT-[A-Z0-9]+", name, flags=re.IGNORECASE)
            kind = next((k for k in KINDS if k in name.lower()), None)
            if m and kind and name.lower().endswith(".xml"):
                found.setdefault(m.group(0).upper(), set()).add(kind)
    return sorted(match for match, kinds in found.items() if len(kinds) == len(KINDS))


def download_files(drive_folder_url: str, data_folder: PathLike, match: str | None = None) -> list[str]:
    """Download the files of the Drive folder (only those of `match` if given) into `data_folder`, without the
    "Copy of " prefix. Files already there are skipped. Returns the local paths."""
    os.makedirs(data_folder, exist_ok=True)
    paths = []
    for file in gdown.download_folder(drive_folder_url, skip_download=True, quiet=True):
        assert not isinstance(file, str)  # skip_download lists the files instead of saving them
        name = os.path.basename(file.path)
        if match is not None and match not in name:
            continue
        if name.lower().startswith(COPY_PREFIX):
            name = name[len(COPY_PREFIX) :]
        path = os.path.join(data_folder, name)
        if os.path.exists(path):
            print(f"File {name} is already downloaded")
        else:
            print(f"Downloading {name}")
            gdown.download(id=file.id, output=path, quiet=False, resume=True)
        paths.append(path)
    return paths


def write_atomically(path: PathLike, write: Callable[[BinaryIO], None]) -> None:
    """Write `path` through write(file) so that, after a crash or a power cut, it is either complete or absent: written
    to path.part, flushed to the disk, then renamed to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as file:
        write(file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


class Progress:
    """Prints every finished step of a long run with an estimate of the time left: the mean time of the steps computed
    so far, times the steps left. Steps found done already (e.g. cached) are counted but not timed."""

    def __init__(self, name: str, total: int):
        """`name`: what the steps are, e.g. "training rows"; `total`: the number of steps."""
        self.name, self.total = name, total
        self.done = self.timed = 0
        self.seconds = 0.0
        self.last = time.monotonic()

    def step(self, label: str, computed: bool = True) -> None:
        """Count one step, named `label`, as done; `computed` False if it was found done already."""
        now = time.monotonic()
        self.done += 1
        if computed:
            self.timed += 1
            self.seconds += now - self.last
        self.last = now
        left = self.total - self.done
        eta = f", about {duration(self.seconds / self.timed * left)} left" if self.timed and left else ""
        print(f"{self.name} {self.done}/{self.total}: {label}{eta}", flush=True)


def duration(seconds: float) -> str:
    """`seconds` as "2 h 05 min", "7 min" or "40 s"."""
    if seconds < 60:
        return f"{round(seconds)} s"
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"
