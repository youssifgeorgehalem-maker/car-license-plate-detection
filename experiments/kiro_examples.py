"""
NumPy-first implementations, library verification, and hand-worked
3x3/5x5 examples (owner: Kerillos, Data and Baseline Engineer).

The implementations themselves live in src/segmentation.py
(convolve2d_zero_padding_numpy, erosion_zero_padding_numpy); this script
prints the hand-worked examples and checks them against OpenCV with the
identical zero-padding border handling.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.segmentation import (  # noqa: E402
    convolve2d_zero_padding_numpy,
    erosion_zero_padding_numpy,
)


def verify_against_opencv():
    """Verify NumPy implementations against OpenCV with identical zero-padding."""
    patch = np.array([
        [10, 20, 30, 40, 50],
        [15, 25, 35, 45, 55],
        [20, 30, 40, 50, 60],
        [25, 35, 45, 55, 65],
        [30, 40, 50, 60, 70],
    ], dtype=np.uint8)

    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    np_gx = convolve2d_zero_padding_numpy(patch, sobel_x)
    cv_gx = cv2.filter2D(patch.astype(np.float64), -1, sobel_x, borderType=cv2.BORDER_CONSTANT)
    max_diff = np.max(np.abs(np_gx - cv_gx))
    print(f"[Conv2D / Sobel-X] max_abs_diff = {max_diff:.6f}")
    assert max_diff == 0.0

    binary_patch = np.array([
        [0, 255, 255, 255, 0],
        [0, 255, 255, 255, 0],
        [0, 255, 255, 255, 0],
        [0, 0,   255, 0,   0],
        [0, 0,   0,   0,   0],
    ], dtype=np.uint8)

    np_eroded = erosion_zero_padding_numpy(binary_patch, 3)
    kernel = np.ones((3, 3), dtype=np.uint8)
    cv_eroded = cv2.erode(binary_patch, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    print(f"[Erosion 3x3] np.array_equal = {np.array_equal(np_eroded, cv_eroded)}")
    assert np.array_equal(np_eroded, cv_eroded)
    print("\nHand-worked 5x5 Sobel-X output:\n", np_gx)
    print("\nHand-worked 5x5 Erosion output:\n", np_eroded)


if __name__ == "__main__":
    verify_against_opencv()
