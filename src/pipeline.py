
import cv2
import numpy as np

from src.segmentation import (
    fixed_threshold,
    otsu_threshold,
    gradient_magnitude,
    segment_edges,
    generate_candidate_boxes
)

from src.morphology import (
    morphological_opening,
    morphological_closing,
    extract_connected_components,
    filter_plate_candidates
)

from src.enhancement import to_grayscale


def _prepare_image(image):
    """Convert input image to grayscale."""

    return to_grayscale(image)


def _extract_plate_boxes(binary, image_shape):
    """Extract geometrically plausible candidate boxes."""

    components = extract_connected_components(binary)

    return filter_plate_candidates(
        components,
        image_shape
    )


def baseline_global_threshold(image):
    """
    Baseline 1:
    Fixed global threshold at 127.
    """

    gray = _prepare_image(image)

    binary = fixed_threshold(gray, 127)

    return _extract_plate_boxes(binary, gray.shape)


def baseline_otsu_opening(image):
    """
    Baseline 2:
    Otsu thresholding followed by 3x3 opening.
    """

    gray = _prepare_image(image)

    binary = otsu_threshold(gray)

    cleaned = morphological_opening(
        binary,
        kernel_size=3
    )

    return _extract_plate_boxes(cleaned, gray.shape)


def pipeline_a(image):
    """
    Pipeline A:
    Gradient magnitude followed by thresholding.
    """

    gray = _prepare_image(image)

    magnitude = gradient_magnitude(gray)

    _, binary = cv2.threshold(
        magnitude,
        50,
        255,
        cv2.THRESH_BINARY
    )

    return _extract_plate_boxes(binary, gray.shape)


def pipeline_b(image):
    """
    Pipeline B:
    Gaussian smoothing followed by Laplacian edge detection.
    """

    gray = _prepare_image(image)

    smoothed = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    laplacian = cv2.Laplacian(
        smoothed,
        cv2.CV_64F
    )

    edges = np.uint8(
        np.clip(np.abs(laplacian), 0, 255)
    )

    _, binary = cv2.threshold(
        edges,
        30,
        255,
        cv2.THRESH_BINARY
    )

    connected = morphological_closing(
        binary,
        kernel_size=5
    )

    return _extract_plate_boxes(
        connected,
        gray.shape
    )


def pipeline_c(image):
    """
    Pipeline C:
    Otsu thresholding, morphological grouping,
    and candidate filtering.
    """

    gray = _prepare_image(image)

    binary = otsu_threshold(gray)

    closed = morphological_closing(
        binary,
        kernel_size=5
    )

    cleaned = morphological_opening(
        closed,
        kernel_size=3
    )

    return _extract_plate_boxes(
        cleaned,
        gray.shape
    )


def get_detector(method_name):
    """Return a detector function by its name."""

    detectors = {
        "baseline1": baseline_global_threshold,
        "baseline2": baseline_otsu_opening,
        "pipeline_a": pipeline_a,
        "pipeline_b": pipeline_b,
        "pipeline_c": pipeline_c
    }

    if method_name not in detectors:
        raise ValueError(
            f"Unknown method: {method_name}"
        )

    return detectors[method_name]
