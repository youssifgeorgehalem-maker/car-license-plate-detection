"""Hand-worked tests for src/metrics.py (all expected values computed by hand)."""

import numpy as np
import pytest

from src.metrics import calculate_iou, calculate_mse, calculate_psnr, iou_matrix_numpy


def test_iou_identical_boxes():
    assert calculate_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint_boxes():
    assert calculate_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    # Intersection 5x10 = 50, union 100 + 100 - 50 = 150.
    assert calculate_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iou_contained_box():
    # Intersection 4x4 = 16, union = 100.
    assert calculate_iou((0, 0, 10, 10), (2, 2, 6, 6)) == pytest.approx(0.16)


def test_iou_matrix_matches_scalar():
    boxes_a = [(0, 0, 10, 10), (5, 5, 20, 20), (100, 100, 110, 115)]
    boxes_b = [(0, 0, 10, 10), (8, 5, 22, 20), (100, 100, 105, 115)]
    matrix = iou_matrix_numpy(boxes_a, boxes_b)
    expected = np.array([
        [calculate_iou(a, b) for b in boxes_b] for a in boxes_a
    ])
    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix, expected)


def test_iou_matrix_empty():
    assert iou_matrix_numpy([], [(0, 0, 1, 1)]).shape == (0, 1)


def test_mse_hand_example():
    a = np.array([[100, 150], [200, 250]], dtype=np.uint8)
    b = np.array([[105, 145], [200, 250]], dtype=np.uint8)
    # Squared differences: 25, 25, 0, 0 -> mean 12.5
    assert calculate_mse(a, b) == pytest.approx(12.5)


def test_psnr_hand_example():
    a = np.array([[100, 150], [200, 250]], dtype=np.uint8)
    b = np.array([[105, 145], [200, 250]], dtype=np.uint8)
    # 10 * log10(255^2 / 12.5) = 37.16 dB
    assert calculate_psnr(a, b) == pytest.approx(37.16, abs=0.01)


def test_psnr_identical_is_inf():
    a = np.zeros((3, 3), dtype=np.uint8)
    assert calculate_psnr(a, a.copy()) == float("inf")


def test_mse_shape_mismatch_raises():
    with pytest.raises(ValueError):
        calculate_mse(np.zeros((2, 2)), np.zeros((3, 3)))
