
import cv2
import numpy as np


def to_grayscale(image):
    """Convert a BGR image to grayscale."""

    if len(image.shape) == 2:
        return image

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def equalize_histogram(gray):
    """Apply global histogram equalization."""

    return cv2.equalizeHist(gray)


def apply_clahe(gray, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply Contrast Limited Adaptive Histogram Equalization."""

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    return clahe.apply(gray)


def adjust_brightness_contrast(gray, alpha=1.0, beta=0):
    """
    Adjust contrast and brightness.

    alpha controls contrast.
    beta controls brightness.
    """

    return cv2.convertScaleAbs(
        gray,
        alpha=alpha,
        beta=beta
    )
