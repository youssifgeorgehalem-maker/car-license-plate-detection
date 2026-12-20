import numpy as np
import pytest

from src.pipeline import (
    _suppress_overlapping_candidates,
    pipeline_c_multiscale_stages,
)


def test_suppression_keeps_best_overlapping_candidate_and_disjoint_boxes():
    candidates = [
        {"box": (0, 0, 10, 10), "score": 10.0, "scale_width": 17},
        {"box": (1, 1, 11, 11), "score": 9.0, "scale_width": 25},
        {"box": (20, 20, 30, 30), "score": 8.0, "scale_width": 9},
    ]

    kept = _suppress_overlapping_candidates(candidates, 0.5)

    assert [candidate["box"] for candidate in kept] == [
        (0, 0, 10, 10),
        (20, 20, 30, 30),
    ]


def test_multiscale_stages_reuse_image_dimensions_and_keep_scale_metadata():
    image = np.zeros((48, 96, 3), dtype=np.uint8)

    result = pipeline_c_multiscale_stages(image)

    assert result["refined"].shape == image.shape[:2]
    assert result["refined"].dtype == np.uint8
    assert len(result["refined_scales"]) == 3
    assert len(result["boxes"]) <= 1
    assert all(candidate["scale_width"] in (9, 17, 25)
               for candidate in result["candidates"])


def test_multiscale_rejects_invalid_widths():
    image = np.zeros((48, 96, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="odd widths"):
        pipeline_c_multiscale_stages(image, closing_widths=(9, 10, 25))
