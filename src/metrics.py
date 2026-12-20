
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


def iou_matrix_numpy(boxes_a, boxes_b):
    """
    Vectorised IoU for every pair of boxes (owner: Youssef, Tech Lead).

    Boxes are (xmin, ymin, xmax, ymax) in zero-based half-open format.
    Returns an (len(boxes_a), len(boxes_b)) float64 array computed with
    NumPy broadcasting; entry [i, j] equals calculate_iou(a[i], b[j]),
    which the tests verify on hand-worked examples.
    """

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = (
        np.maximum(0.0, inter_x2 - inter_x1)
        * np.maximum(0.0, inter_y2 - inter_y1)
    )

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(
        0.0, a[:, 3] - a[:, 1]
    )
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(
        0.0, b[:, 3] - b[:, 1]
    )

    union = area_a[:, None] + area_b[None, :] - inter

    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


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
