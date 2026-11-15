import argparse

from data_loading.util import DATA_FOLDER, DRIVE_FOLDER_URL, PathLike, download_files


def extract_full_dataset(
    drive_folder_url: str = DRIVE_FOLDER_URL,
    output_dir: PathLike = DATA_FOLDER,
) -> list[str]:
    """Download the XML files of all matches. Returns their local paths."""
    return download_files(drive_folder_url, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Download the XML files of all matches from the team's Drive folder")
    parser.add_argument(
        "-o", "--output-dir",
        dest="output_dir",
        type=str,
        default=DATA_FOLDER,
    )
    args = parser.parse_args()
    extract_full_dataset(DRIVE_FOLDER_URL, args.output_dir)


if __name__ == "__main__":
    main()
