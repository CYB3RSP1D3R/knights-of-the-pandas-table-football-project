from data_loading.util import DATA_FOLDER, DRIVE_FOLDER_URL, PathLike, download_files


def extract_one_match(
    drive_folder_url: str = DRIVE_FOLDER_URL,
    match_name: str = "J03WPY",
    data_folder: PathLike = DATA_FOLDER,
) -> list[str]:
    """Download the three XML files of one match. Returns their local paths."""
    return download_files(drive_folder_url, data_folder, match=match_name)
