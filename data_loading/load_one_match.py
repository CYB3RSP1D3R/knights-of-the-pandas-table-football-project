import json
import subprocess
import os

import gdown


def extract_one_match(
    drive_folder_url: str = "https://drive.google.com/drive/folders/1eXoKkYhfr1de2nLGrvAXKmycJ2Cb1Hga",
    match_name: str = "J03WPY",
    data_folder: str = "match_data",
) -> None:
    os.makedirs(data_folder, exist_ok=True)
    result = subprocess.run(["gdown", drive_folder_url, "--json"], capture_output=True, text=True)
    file_list = json.loads(result.stdout)

    for item in file_list:
        file_name = item.get("path", "")
        file_url = item.get("url", "")
        if match_name in file_name:
            if file_name[:8].lower() == "copy of ":
                file_name = file_name[8:]
            save_path = os.path.join(data_folder, file_name)
            if os.path.exists(save_path):
                print(f"File {file_name} is already downloaded")
                continue
            print(f"Downloading matching file: {file_name}")
            gdown.download(url=file_url, output=save_path, quiet=False)
