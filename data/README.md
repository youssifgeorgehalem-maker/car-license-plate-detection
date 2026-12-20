# Dataset

Source: [Car License Plate Detection (Kaggle, andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection)
Licence: CC0 1.0 Public Domain (https://creativecommons.org/publicdomain/zero/1.0/)

433 images (`Cars0.png` … `Cars432.png`), 433 Pascal VOC XML annotations,
471 plate bounding boxes. The raw dataset is **not** stored in git
(see `.gitignore`); place it as follows:

```text
data/
  images/        Cars0.png ... Cars432.png
  annotations/   Cars0.xml ... Cars432.xml
```

## Getting the data

Option 1 - team Google Drive mirror:
https://drive.google.com/drive/folders/1vPOJheRdCFzVoAn6ADvNLEsgPa-R0P_z?usp=drive_link

Option 2 - Kaggle (requires a free Kaggle account + API token):

```bash
pip install kaggle
python data/download.py
```

`download.py` downloads the dataset zip with the Kaggle API and extracts
`images/` and `annotations/` into `data/`. The fixed development/test
split (303/130, seed 42) is recorded in `dataset_split.json` at the
repository root and must not be changed.
