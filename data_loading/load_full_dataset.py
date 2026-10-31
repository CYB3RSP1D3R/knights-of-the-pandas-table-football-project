import argparse
import os

import gdown


def extract_full_dataset(
    drive_folder_url: str,
    output_dir: str,
):
    gdown.download_folder(drive_folder_url, output_dir)
    for _, _, file in os.listdir(output_dir):
        if file[:8].lower() == "copy of ":
            os.rename(file, file[8:])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o", "--output-dir",
        dest="output_dir",
        type=str, 
        default="data_matches",
    )
    args = parser.parse_args()
    extract_full_dataset(
        "https://drive.google.com/drive/folders/1eXoKkYhfr1de2nLGrvAXKmycJ2Cb1Hga",
        args.output_dir
    )


if __name__ == "__main__":
    main()
