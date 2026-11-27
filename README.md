
# Car License Plate Detection

## CSE281 – Digital Image Processing Project

**Alamein International University**

## 1. Project Overview

This project aims to detect and localize vehicle license plates in car images using classical Digital Image Processing techniques.

The project uses Python and OpenCV to process images, identify potential license plate regions, and evaluate detection accuracy.

No machine learning or neural network models are used.

## 2. Dataset

We use the [Car License Plate Detection Dataset](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection).

- Images: 433
- Annotation files: 433 (Pascal VOC XML)
- Ground-truth bounding boxes: 471
- License: CC0 1.0 Public Domain

[Dataset License](https://creativecommons.org/publicdomain/zero/1.0/)

**Note:** Download the dataset separately and place its contents in the folders described below. The raw dataset is not stored in this GitHub repository.

## 3. Techniques Used

The project explores the following classical image processing techniques:

- Grayscale conversion
- Global thresholding
- Otsu thresholding
- Gradient magnitude and edge detection
- Gaussian smoothing
- Laplacian filtering
- Morphological opening and closing
- Connected-component analysis
- Geometric candidate filtering

## 4. Project Structure

```text
Car-License-Plate-Detection/
│
├── docs/
│   ├── milestone_1.md
│   ├── milestone_2.md
│   └── submission_checklist.md
│
├── data/
│   ├── images/
│   └── annotations/
│
├── experiments/
│   ├── baseline_results.csv
│   └── visualization scripts
│
├── notebooks/
│   └── 01_image_analysis.ipynb
│
├── src/
│   ├── data.py
│   ├── enhancement.py
│   ├── restoration.py
│   ├── frequency.py
│   ├── segmentation.py
│   ├── morphology.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── evaluate.py
│   └── run_pipeline.py
│
├── dataset_split.json
├── download.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Installation

Install Python, then install the required libraries:

```bash
pip install numpy opencv-python matplotlib scipy
```

## 6. Dataset Setup

Download and extract the dataset.

Place the images and annotations in:

```text
data/images/
data/annotations/
```

The dataset split file is `dataset_split.json`.

The dataset is divided into:

- Development set: 303 images
- Test set: 130 images

The test set is reserved for final evaluation.

## 7. Baseline Methods

Two baseline methods have been implemented and evaluated on the development set:

1. Global Thresholding (127)
2. Otsu Thresholding followed by 3×3 Morphological Opening

The resulting binary masks are converted into candidate bounding boxes for localization evaluation.

## 8. Evaluation Metrics

- **IoU:** Measures bounding-box overlap.
- **Precision:** Measures the proportion of correct detections.
- **Recall:** Measures the proportion of ground-truth plates detected.
- **F1-score:** Combines precision and recall.
- **MSE and PSNR:** Used for image-quality and restoration experiments.

## 9. Baseline Results

| Metric | Global Threshold | Otsu + Opening |
|---|---:|---:|
| Precision | 0.0451 | 0.0461 |
| Recall | 0.4606 | 0.4030 |
| F1-score | 0.0822 | 0.0828 |
| Mean IoU | 0.7530 | 0.7455 |

Results are based on the 303 development images. Mean IoU is calculated over matched detections only.

## 10. Team Members

- Youssef George
- Kerillos Younan
- Nader Elsayed
- Bassent Ekramy

## 11. Project Documentation

See the `docs/` folder for:

- Milestone 1 – Project Proposal
- Milestone 2 – Dataset Analysis and Baseline Evaluation
- Submission Checklist

---

**Course:** CSE281 – Digital Image Processing  
**University:** Alamein International University
