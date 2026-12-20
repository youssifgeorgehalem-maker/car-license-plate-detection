
# Milestone 2 – Dataset Analysis and Baseline Evaluation

## 1. Dataset Analysis

The dataset contains 433 images and 433 XML annotation files, with 471 license plate bounding boxes.

| Property | Result |
|---|---:|
| Total images | 433 |
| Total annotations | 433 |
| Total bounding boxes | 471 |
| Average image width | 425 pixels |
| Average image height | 292 pixels |
| Average plate width | 97.8 pixels |
| Average plate height | 35.2 pixels |

Sample images were inspected to study variations in plate size, viewing angle, visibility and background complexity.

## 2. Annotation Validation

- Missing images: 0
- Invalid bounding boxes: 0
- Bounding boxes checked: 471

## 3. Dataset Split

The dataset was shuffled using random seed 42.

| Split | Images |
|---|---:|
| Development (70%) | 303 |
| Test (30%) | 130 |
| **Total** | **433** |

The test set is reserved for final evaluation and is not used for parameter tuning.

## 4. Evaluation Metrics

Implemented and tested:
- IoU – bounding box localization.
- MSE – image difference measurement.
- PSNR – image quality measurement.

## 5. Baseline Methods

**Baseline 1: Global Thresholding**
- Convert image to grayscale.
- Apply a fixed threshold of 127.

**Baseline 2: Otsu Thresholding**
- Convert image to grayscale.
- Apply Otsu thresholding.
- Apply morphological opening with a 3×3 kernel.

Connected-component extraction and geometric candidate filtering convert the resulting binary masks into predicted bounding boxes for evaluation.

## 6. Baseline Results

Both methods were evaluated on the 303 development images using IoU threshold 0.5.

| Metric | Global Threshold | Otsu + Opening |
|---|---:|---:|
| TP | 152 | 133 |
| FP | 3215 | 2750 |
| FN | 178 | 197 |
| Precision | 0.0451 | 0.0461 |
| Recall | 0.4606 | 0.4030 |
| F1-score | 0.0822 | 0.0828 |
| Mean IoU (matched only, secondary) | 0.7530 | 0.7455 |
| Mean IoU (all-GT, primary) | 0.3468 | 0.3004 |

Primary Mean IoU uses the all-GT denominator (unmatched GT boxes count
0) as implemented in `src/evaluate.py`; the matched-only value answers
"when the plate is found, how tight is the box?" and is always labelled.

## 7. Implementation

The project is organized into Python modules for:
- Data loading and annotation handling.
- Image enhancement and restoration.
- Frequency-domain processing.
- Segmentation and edge detection.
- Morphological operations.
- Detection pipelines and evaluation.

Three additional pipelines (A, B and C) have since been implemented, tuned on the development set, and evaluated (see `experiments/experiment_log.csv` and the final report). The held-out test set was evaluated once, after the final configuration was frozen (`experiments/results/test_evaluation_summary.csv`).

## 8. Colab Notebook

`01_image_analysis.ipynb` is used for:
- Loading the dataset from Google Drive.
- Displaying sample images and grayscale histograms.
- Visualizing ground-truth bounding boxes.
- Calculating dataset statistics.
- Validating annotations.
- Creating the reproducible dataset split.

## 9. Milestone 2 Status

- [x] Dataset analysis
- [x] Annotation validation
- [x] Development/test split
- [x] Evaluation metrics implemented and tested
- [x] First baseline implemented and evaluated
- [x] Second baseline implemented and evaluated
- [x] Advanced pipelines evaluated (development set; final results in the report)
- [x] Final test-set evaluation (single run after freezing; see experiments/results/test_evaluation_summary.csv)
