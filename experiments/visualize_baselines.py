
import cv2
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import get_sample
from src.pipeline import (
    baseline_global_threshold,
    baseline_otsu_opening
)

# Load the sample image and its ground truth
sample = get_sample(
    "Cars0.png",
    "data/images",
    "data/annotations"
)

image = sample["image"]
ground_truth = sample["boxes"]

def draw_boxes(image, predictions, ground_truth, title):
    result = image.copy()

    # Ground-truth boxes in green
    for box in ground_truth:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Predicted boxes in red
    for box in predictions:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 1)

    cv2.imwrite(title, result)


global_boxes = baseline_global_threshold(image)
otsu_boxes = baseline_otsu_opening(image)

draw_boxes(
    image, global_boxes, ground_truth,
    "Cars0_global_baseline.png"
)

draw_boxes(
    image, otsu_boxes, ground_truth,
    "Cars0_otsu_baseline.png"
)

print("Visualization images saved successfully!")
