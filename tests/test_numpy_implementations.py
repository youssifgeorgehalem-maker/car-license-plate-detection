"""
NumPy implementations checked against OpenCV/SciPy with identical border
handling (spec 3.4). All data is synthetic, so these tests run in CI on a
fresh clone without the dataset.
"""

import cv2
import numpy as np
import pytest

rng = np.random.default_rng(42)


def random_gray(shape=(32, 40)):
    return rng.integers(0, 256, shape, dtype=np.uint8)


def test_otsu_numpy_matches_opencv():
    from src.segmentation import otsu_threshold_numpy

    gray = random_gray()
    threshold, binary = otsu_threshold_numpy(gray)
    cv_threshold, cv_binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert threshold == int(cv_threshold)
    assert np.array_equal(binary, cv_binary)


def test_sobel_numpy_matches_opencv():
    from src.segmentation import sobel_numpy

    gray = random_gray()
    gx, gy, magnitude = sobel_numpy(gray)
    cv_gx = cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 1, 0,
                      ksize=3, borderType=cv2.BORDER_REFLECT_101)
    cv_gy = cv2.Sobel(gray.astype(np.float64), cv2.CV_64F, 0, 1,
                      ksize=3, borderType=cv2.BORDER_REFLECT_101)
    assert np.max(np.abs(gx - cv_gx)) < 1e-9
    assert np.max(np.abs(gy - cv_gy)) < 1e-9
    assert np.allclose(magnitude, np.hypot(gx, gy))


def test_morphology_numpy_matches_opencv():
    from src.morphology import (
        closing_numpy,
        dilate_numpy,
        erode_numpy,
        opening_numpy,
        structuring_element,
    )

    binary = (random_gray((24, 30)) > 128).astype(np.uint8) * 255
    kernel = structuring_element("rect", 3)
    assert np.array_equal(erode_numpy(binary, kernel), cv2.erode(binary, kernel))
    assert np.array_equal(dilate_numpy(binary, kernel), cv2.dilate(binary, kernel))
    assert np.array_equal(
        opening_numpy(binary, kernel),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel))
    assert np.array_equal(
        closing_numpy(binary, kernel),
        cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel))


def test_fill_holes_numpy_matches_scipy():
    from scipy import ndimage

    from src.morphology import fill_holes_numpy

    binary = np.zeros((9, 9), dtype=np.uint8)
    binary[2:7, 2:7] = 255
    binary[4, 4] = 0  # enclosed hole
    expected = ndimage.binary_fill_holes(binary > 0).astype(np.uint8) * 255
    assert np.array_equal(fill_holes_numpy(binary), expected)


def test_histogram_equalization_numpy_matches_opencv():
    from src.enhancement import equalize_histogram, histogram_equalization_numpy

    gray = random_gray()
    assert np.array_equal(
        histogram_equalization_numpy(gray), equalize_histogram(gray))


def test_mean_and_median_numpy_match_opencv():
    from src.enhancement import mean_filter_numpy, mean_smoothing
    from src.restoration import median_denoising, median_denoising_numpy

    gray = random_gray()
    assert np.array_equal(mean_filter_numpy(gray, 3), mean_smoothing(gray, 3))
    assert np.array_equal(
        median_denoising_numpy(gray, 3), median_denoising(gray, 3))


def test_gaussian_numpy_close_to_opencv():
    from src.enhancement import gaussian_filter_numpy, gaussian_smoothing

    gray = random_gray()
    ours = gaussian_filter_numpy(gray, 5, sigma=1.0)
    theirs = gaussian_smoothing(gray, 5, sigma=1.0)
    assert np.max(np.abs(ours.astype(int) - theirs.astype(int))) <= 1


def test_kerillos_zero_padding_versions_match_opencv():
    from src.segmentation import (
        convolve2d_zero_padding_numpy,
        erosion_zero_padding_numpy,
    )

    gray = random_gray((16, 18))
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ours = convolve2d_zero_padding_numpy(gray, sobel_x)
    theirs = cv2.filter2D(gray.astype(np.float64), -1, sobel_x,
                          borderType=cv2.BORDER_CONSTANT)
    assert np.max(np.abs(ours - theirs)) == 0.0

    binary = (gray > 128).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    theirs = cv2.erode(binary, kernel, borderType=cv2.BORDER_CONSTANT,
                       borderValue=0)
    assert np.array_equal(erosion_zero_padding_numpy(binary, 3), theirs)


def test_frequency_roundtrip_and_masks():
    from src.frequency import (
        apply_fft,
        apply_inverse_fft,
        butterworth_low_pass_mask,
        create_frequency_distance,
    )

    image = random_gray((20, 24)).astype(np.float32)
    reconstructed = apply_inverse_fft(apply_fft(image))
    assert np.max(np.abs(reconstructed - image)) < 1e-3

    mask = butterworth_low_pass_mask((20, 24), cutoff=10, order=2)
    distance = create_frequency_distance((20, 24))
    centre = np.unravel_index(np.argmin(distance), distance.shape)
    assert mask[centre] == pytest.approx(1.0)


def test_seeded_noise_is_reproducible():
    from src.data import add_controlled_noise
    from src.restoration import add_gaussian_noise

    image = random_gray((16, 16))
    assert np.array_equal(
        add_gaussian_noise(image, sigma=15, random_state=7),
        add_gaussian_noise(image, sigma=15, random_state=7))
    assert np.array_equal(
        add_controlled_noise(image, "gaussian", 0.05, seed=3),
        add_controlled_noise(image, "gaussian", 0.05, seed=3))
    assert not np.array_equal(
        add_controlled_noise(image, "gaussian", 0.05, seed=3),
        add_controlled_noise(image, "gaussian", 0.05, seed=4))


def test_rank_plate_candidates_prefers_plate_like_box():
    from src.morphology import rank_plate_candidates

    components = [
        {"box": (0, 0, 200, 25), "area": 4500, "width": 200, "height": 25},  # aspect 8, larger but un-plate-like
        {"box": (0, 0, 96, 30), "area": 2700, "width": 96, "height": 30},    # aspect 3.2 plate-like
    ]
    ranked = rank_plate_candidates(components, edge_map=np.full((120, 220), 128, np.uint8))
    assert ranked[0]["box"] == (0, 0, 96, 30)
    assert "score" in ranked[0]


def test_final_pipeline_smoke_on_synthetic_image():
    from src.pipeline import pipeline_c

    image = rng.integers(0, 256, (120, 180, 3), dtype=np.uint8)
    boxes = pipeline_c(image)
    assert isinstance(boxes, list)
    assert len(boxes) <= 1  # top_k = 1 by design
