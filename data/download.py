"""
Download the Car License Plate Detection dataset from Kaggle.

Requires a free Kaggle account:
  1. pip install kaggle
  2. Create an API token at https://www.kaggle.com/settings (Download
     kaggle.json) and place it at ~/.kaggle/kaggle.json
  3. python data/download.py

Downloads and unzips the dataset into data/images and
data/annotations (both git-ignored). If the Kaggle API is not
available, follow the Google Drive mirror link in data/README.md.
"""

import sys
import zipfile
from pathlib import Path

DATASET = "andrewmvd/car-plate-detection"
DATA_DIR = Path(__file__).resolve().parent


def main():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("The 'kaggle' package is not installed.")
        print("Run: pip install kaggle   (then see data/README.md)")
        return 1

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:  # noqa: BLE001 - guidance message only
        print(f"Kaggle authentication failed: {exc}")
        print("Place your API token at ~/.kaggle/kaggle.json "
              "(https://www.kaggle.com/settings), or use the Drive "
              "mirror linked in data/README.md.")
        return 1

    zip_path = DATA_DIR / "car-plate-detection.zip"
    api.dataset_download_file(DATASET, "car-plate-detection.zip",
                              path=str(DATA_DIR)) \
        if hasattr(api, "dataset_download_file") else None

    if not zip_path.exists():
        # Fallback: download the whole dataset archive.
        api.dataset_download_cli(DATASET, path=str(DATA_DIR), unzip=False)
        zip_path = DATA_DIR / "car-plate-detection.zip"

    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(DATA_DIR)

    print("Done. Expected layout:")
    print("  data/images/Cars0.png ... Cars432.png")
    print("  data/annotations/Cars0.xml ... Cars432.xml")
    print("If the extracted folder nesting differs, move the two folders "
          "so they sit directly under data/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
