"""
NumPy-first implementations, library verification, and hand-worked 3x3/5x5 examples.
"""

import cv2
import numpy as np


def numpy_conv2d(image, kernel):
    """2D convolution/correlation in NumPy with zero-padding."""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float64), ((pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    out = np.zeros_like(image, dtype=np.float64)
    for r in range(image.shape[0]):
        for c in range(image.shape[1]):
            out[r, c] = np.sum(padded[r:r + kh, c:c + kw] * kernel)
    return out


def numpy_erosion(binary, kernel_size=3):
    """Binary morphological erosion in NumPy with zero-padding."""
    pad = kernel_size // 2
    padded = np.pad(binary > 0, ((pad, pad), (pad, pad)), mode="constant", constant_values=False)
    out = np.zeros_like(binary, dtype=np.uint8)
    for r in range(binary.shape[0]):
        for c in range(binary.shape[1]):
            if np.all(padded[r:r + kernel_size, c:c + kernel_size]):
                out[r, c] = 255
    return out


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
    np_gx = numpy_conv2d(patch, sobel_x)
    cv_gx = cv2.filter2D(patch.astype(np.float64), -1, sobel_x, borderType=cv2.BORDER_CONSTANT)
    max_diff = np.max(np.abs(np_gx - cv_gx))
    print(f"[Conv2D / Sobel-X] max_abs_diff = {max_diff:.6f}")

    binary_patch = np.array([
        [0, 255, 255, 255, 0],
        [0, 255, 255, 255, 0],
        [0, 255, 255, 255, 0],
        [0, 0,   255, 0,   0],
        [0, 0,   0,   0,   0],
    ], dtype=np.uint8)

    np_eroded = numpy_erosion(binary_patch, 3)
    kernel = np.ones((3, 3), dtype=np.uint8)
    cv_eroded = cv2.erode(binary_patch, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    print(f"[Erosion 3x3] np.array_equal = {np.array_equal(np_eroded, cv_eroded)}")
    print("\nHand-worked 5x5 Sobel-X output:\n", np_gx)
    print("\nHand-worked 5x5 Erosion output:\n", np_eroded)


if __name__ == "__main__":
    verify_against_opencv()
