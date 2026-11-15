"""Options of the tests that read the matches: pytest --data-folder <folder> --cache <folder> (default: the
pipelines' folders)."""

from pathlib import Path

import pytest

from data_loading.util import DATA_FOLDER
from pipelines.match_tables import CACHE


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--data-folder", default=DATA_FOLDER, help="folder with the matches' XML files")
    parser.addoption("--cache", default=str(CACHE), help="folder of the cached per-match tables")


@pytest.fixture(scope="session")
def data_folder(request: pytest.FixtureRequest) -> Path:
    return Path(request.config.getoption("--data-folder"))


@pytest.fixture(scope="session")
def cache(request: pytest.FixtureRequest) -> Path:
    return Path(request.config.getoption("--cache"))
