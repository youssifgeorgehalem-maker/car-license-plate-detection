
import numpy as np


def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two bounding boxes."""

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection_area = intersection_width * intersection_height

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union_area = area1 + area2 - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def calculate_mse(original, processed):
    """Calculate Mean Squared Error."""

    original = np.asarray(original, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)

    if original.shape != processed.shape:
        raise ValueError("Images must have the same dimensions.")

    return np.mean((original - processed) ** 2)


def calculate_psnr(original, processed):
    """Calculate Peak Signal-to-Noise Ratio."""

    mse = calculate_mse(original, processed)

    if mse == 0:
        return float("inf")

    return 10 * np.log10((255.0 ** 2) / mse)
