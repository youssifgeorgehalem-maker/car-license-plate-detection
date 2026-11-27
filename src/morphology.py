
import cv2
import numpy as np


def morphological_opening(binary, kernel_size=3):
    """
    Remove small foreground noise using morphological opening.
    """

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    return cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )


def morphological_closing(binary, kernel_size=3):
    """
    Connect nearby foreground regions using morphological closing.
    """

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    return cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )


def remove_small_components(binary, min_area=20):
    """
    Remove connected components smaller than min_area.
    """

    number_of_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    cleaned = np.zeros_like(binary)

    for i in range(1, number_of_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            cleaned[labels == i] = 255

    return cleaned


def extract_connected_components(binary):
    """
    Extract bounding boxes and areas of connected components.
    """

    number_of_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    components = []

    for i in range(1, number_of_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        area = stats[i, cv2.CC_STAT_AREA]

        components.append({
            "box": (x, y, x + width, y + height),
            "area": area,
            "width": width,
            "height": height
        })

    return components


def filter_plate_candidates(components, image_shape):
    """
    Filter components using basic plate geometry.

    These are initial experimental constraints, not final tuned values.
    """

    image_height, image_width = image_shape[:2]

    candidates = []

    for component in components:

        x1, y1, x2, y2 = component["box"]

        width = component["width"]
        height = component["height"]
        area = component["area"]

        if height == 0:
            continue

        aspect_ratio = width / height

        if (
            width >= image_width * 0.03
            and height >= image_height * 0.015
            and area >= 20
            and 1.2 <= aspect_ratio <= 8.0
        ):
            candidates.append(component["box"])

    return candidates
