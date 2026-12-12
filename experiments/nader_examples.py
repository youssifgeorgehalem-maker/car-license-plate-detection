import sys
from pathlib import Path

import cv2
import numpy as np

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.enhancement import (
    mean_filter_numpy,
    mean_smoothing,
    gaussian_filter_numpy,
    histogram_equalization_numpy,
    equalize_histogram,
)

from src.restoration import (
    median_denoising_numpy,
    median_denoising,
    mean_denoising_numpy,
    mean_denoising,
)

from src.frequency import (
    apply_fft,
    apply_inverse_fft,
)


def print_matrix(title, matrix):
    print(f"\n{title}")
    print(matrix)


def compare_images(name, image_a, image_b):
    """Print maximum and average absolute differences."""
    difference = np.abs(
        image_a.astype(np.float32) -
        image_b.astype(np.float32)
    )

    print(f"\n{name}")
    print("Maximum Difference:", difference.max())
    print("Mean Difference:", difference.mean())


def example_mean_filter():
    print("\n========== MEAN FILTER EXAMPLE ==========")

    image = np.array([
        [10, 20, 30],
        [40, 50, 60],
        [70, 80, 90]
    ], dtype=np.uint8)

    print_matrix("Original Matrix:", image)

    result = mean_filter_numpy(image, 3)

    print_matrix("NumPy Mean Filter:", result)


def example_median_filter():
    print("\n========== MEDIAN FILTER EXAMPLE ==========")

    image = np.array([
        [10, 10, 10, 10, 10],
        [10, 10, 255, 10, 10],
        [10, 10, 10, 10, 10],
        [10, 10, 10, 10, 10],
        [10, 10, 10, 10, 10]
    ], dtype=np.uint8)

    print_matrix("Noisy Matrix:", image)

    result = median_denoising_numpy(image, 3)

    print_matrix("Median Filter Result:", result)


def example_mean_comparison():
    print("\n========== NUMPY VS OPENCV MEAN ==========")

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, (64, 64), dtype=np.uint8
    )

    numpy_result = mean_filter_numpy(image, 3)

    opencv_result = mean_smoothing(image, 3)

    compare_images(
        "Mean Filter Comparison",
        numpy_result,
        opencv_result
    )


def example_median_comparison():
    print("\n========== NUMPY VS OPENCV MEDIAN ==========")

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, (64, 64), dtype=np.uint8
    )

    numpy_result = median_denoising_numpy(image, 3)

    opencv_result = median_denoising(image, 3)

    compare_images(
        "Median Filter Comparison",
        numpy_result,
        opencv_result
    )


def example_histogram_equalization():
    print("\n========== HISTOGRAM EQUALIZATION ==========")

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 120, (64, 64), dtype=np.uint8
    )

    numpy_result = histogram_equalization_numpy(image)

    opencv_result = equalize_histogram(image)

    compare_images(
        "Histogram Equalization Comparison",
        numpy_result,
        opencv_result
    )


def example_fourier_transform():
    print("\n========== FOURIER TRANSFORM ==========")

    image = np.array([
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 100, 110, 120],
        [130, 140, 150, 160]
    ], dtype=np.float32)

    fft = apply_fft(image)

    reconstructed = apply_inverse_fft(fft)

    print_matrix(
        "Reconstructed Image:",
        np.round(reconstructed, 2)
    )

    print(
        "Reconstruction Error:",
        np.max(np.abs(image - reconstructed))
    )


def run_all_examples():
    example_mean_filter()
    example_median_filter()
    example_mean_comparison()
    example_median_comparison()
    example_histogram_equalization()
    example_fourier_transform()

    print("\nAll examples completed.")


if __name__ == "__main__":
    run_all_examples()
