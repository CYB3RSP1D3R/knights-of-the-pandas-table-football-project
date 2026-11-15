import os
import re

import gdown

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1eXoKkYhfr1de2nLGrvAXKmycJ2Cb1Hga"  # the team's six matches
DATA_FOLDER = "data_matches"  # default local folder for the downloaded XML files
KINDS = ("matchinformation", "positions_raw", "events_raw")  # the three DFL files of a match
COPY_PREFIX = "copy of "  # Drive names shared copies "Copy of <name>"
PathLike = str | os.PathLike


def xml(kind: str, match: str, data_folder: PathLike) -> str:
    """Path of the `kind` file (one of KINDS) of `match` (e.g. "J03WPY" or "DFL-MAT-J03WPY") in `data_folder`."""
    for folder, _, names in os.walk(data_folder):
        for name in names:
            if match in name and kind in name:
                return os.path.join(folder, name)
    raise FileNotFoundError(f"No {kind} file for {match} in {data_folder}")


def match_ids(data_folder: PathLike) -> list[str]:
    """Sorted IDs ("DFL-MAT-...") of the matches in `data_folder` that have all three files."""
    found = {}
    for _, _, names in os.walk(data_folder):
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
