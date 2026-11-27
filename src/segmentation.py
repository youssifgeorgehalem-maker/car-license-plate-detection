
import cv2
import numpy as np


def fixed_threshold(gray, threshold=127):
    """
    Apply fixed global thresholding.

    This is our required Baseline 1.
    """

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return binary


def otsu_threshold(gray):
    """
    Apply Otsu automatic thresholding.

    This will be used in Baseline 2.
    """

    threshold_value, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def gradient_magnitude(gray):
    """
    Calculate image gradient magnitude using Sobel operators.
    """

    gray = gray.astype(np.float32)

    gradient_x = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(gradient_x, gradient_y)

    magnitude = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return magnitude.astype(np.uint8)


def segment_edges(gray, threshold=50):
    """
    Convert gradient magnitude into a binary edge mask.
    """

    magnitude = gradient_magnitude(gray)

    _, edges = cv2.threshold(
        magnitude,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return edges


def generate_candidate_boxes(binary, min_area=20):
    """
    Extract bounding boxes from connected foreground components.
    """

    number_of_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    boxes = []

    for i in range(1, number_of_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            boxes.append(
                (x, y, x + width, y + height)
            )

    return boxes
