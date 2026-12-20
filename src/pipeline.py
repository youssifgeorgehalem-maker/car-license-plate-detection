"""
Baselines and Pipelines A, B and C (Detection and localisation track).

Final pipeline C data flow (dtype/range between stages):

    raw BGR uint8
      -> grayscale uint8 0-255            (to_grayscale)
      -> Gaussian-smoothed uint8 0-255    (5x5, kernel tuned on dev)
      -> vertical-edge (Sobel-x) uint8    (edge_map, direction-specific)
      -> binary uint8 {0, 255}            (Otsu threshold)
      -> refined binary uint8 {0, 255}    (wide closing 17x5 rect,
                                           opening 3x3, hole filling)
      -> candidate boxes                  (connected components +
                                           geometry filter)
      -> ranked top-1 box                 (area x fill x aspect x
                                           edge-density score)

Pipeline A: gradient magnitude + fixed threshold (spec Detection A).
Pipeline B: adds Gaussian smoothing, direction-specific Sobel-x edges
            and a small closing for edge linking (spec Detection B;
            LoG was compared and rejected on dev data).
Pipeline C: adds tuned morphological grouping (wide closing), hole
            filling and candidate selection by area/shape/edge score
            (spec Detection C). This is the final pipeline; every
            parameter lives in configs/config.yaml (section
            ``pipeline_c``) and in FINAL_CONFIG below, which is used
            when PyYAML is not installed.
"""

from pathlib import Path

import cv2
import numpy as np

from src.enhancement import to_grayscale
from src.morphology import (
    extract_connected_components,
    fill_holes,
    filter_plate_candidates,
    morphological_closing,
    morphological_opening,
    rank_plate_candidates,
)
from src.metrics import calculate_iou
from src.segmentation import (
    apply_threshold,
    edge_map,
    fixed_threshold,
    gradient_magnitude,
    otsu_threshold,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"

# Defaults identical to configs/config.yaml; values tuned on the
# DEVELOPMENT set only (experiments/experiment_log.csv).
FINAL_CONFIG = {
    "blur": 5,
    "edge": "sobel_x",
    "threshold": "otsu",
    "fixed_value": 127,
    "block_size": 31,
    "c_value": -5,
    "se_shape": "rect",
    "se_width": 17,
    "se_height": 5,
    "open_size": 3,
    "fill_holes": True,
    "ranking": "score",  # score | area
    "target_aspect": 3.2,
    "aspect_sigma": 0.6,
    "edge_weight": 0.5,
    "top_k": 1,
}

PIPELINE_B_CONFIG = {
    "blur": 5,
    "edge": "sobel_x",
    "threshold": "otsu",
    "closing_width": 9,
    "closing_height": 3,
}

PIPELINE_A_CONFIG = {"threshold_value": 50}


def load_final_config(config_path=CONFIG_PATH):
    """
    Return the final-pipeline configuration.

    Reads configs/config.yaml when PyYAML is available and the file has
    a pipeline_c section; otherwise returns a copy of FINAL_CONFIG.
    """

    config = dict(FINAL_CONFIG)

    try:
        import yaml
    except ImportError:
        return config

    path = Path(config_path)
    if not path.exists():
        return config

    with open(path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    section = data.get("pipeline_c") or {}
    for key, value in section.items():
        if key in config:
            config[key] = value

    return config


def _prepare_image(image):
    """Convert input image to grayscale uint8 0-255."""

    return to_grayscale(image)


def _extract_plate_boxes(binary, image_shape):
    """Extract geometrically plausible candidate boxes."""

    components = extract_connected_components(binary)

    return filter_plate_candidates(components, image_shape)


def baseline_global_threshold(image):
    """Baseline 1: fixed global threshold at 127 on raw grayscale."""

    gray = _prepare_image(image)

    binary = fixed_threshold(gray, 127)

    return _extract_plate_boxes(binary, gray.shape)


def baseline_otsu_opening(image):
    """Baseline 2: Otsu thresholding followed by 3x3 opening."""

    gray = _prepare_image(image)

    binary = otsu_threshold(gray)

    cleaned = morphological_opening(binary, kernel_size=3)

    return _extract_plate_boxes(cleaned, gray.shape)


def pipeline_a(image):
    """
    Pipeline A: Sobel gradient magnitude + fixed threshold (50).

    No smoothing and no morphology: edges of every strong structure in
    the scene survive, which is exactly the weakness B and C fix.
    """

    gray = _prepare_image(image)

    magnitude = gradient_magnitude(gray)

    _, binary = cv2.threshold(
        magnitude,
        PIPELINE_A_CONFIG["threshold_value"],
        255,
        cv2.THRESH_BINARY,
    )

    return _extract_plate_boxes(binary, gray.shape)


def pipeline_b(image):
    """
    Pipeline B: Gaussian smoothing + direction-specific (Sobel-x) edges
    + small closing for edge linking.

    Smoothing suppresses texture noise before edge detection; Sobel-x
    keeps only vertical edges, which characters produce densely (the
    dev ablation showed LoG, responding in all directions, is far
    worse: F1 0.038 vs 0.320 in the tuned configuration). A 9x3 closing
    links nearby edge fragments. Still no wide morphological grouping,
    hole filling or candidate ranking - that is Pipeline C.
    """

    gray = _prepare_image(image)

    size = PIPELINE_B_CONFIG["blur"]
    smoothed = cv2.GaussianBlur(gray, (size, size), 0)

    edges = edge_map(smoothed, PIPELINE_B_CONFIG["edge"])

    binary = apply_threshold(edges, PIPELINE_B_CONFIG["threshold"])

    closing = (
        PIPELINE_B_CONFIG["closing_width"],
        PIPELINE_B_CONFIG["closing_height"],
    )
    linked = morphological_closing(binary, closing, "rect")

    return _extract_plate_boxes(linked, gray.shape)


def pipeline_c_stages(image, config=None):
    """
    Final pipeline with every intermediate stage returned (for the demo).

    Returns a dict with gray / smoothed / edges / binary / refined
    images (uint8), the ranked candidate components and the final
    boxes (top_k after ranking).
    """

    if config is None:
        config = load_final_config()

    gray = _prepare_image(image)

    smoothed = gray
    if config["blur"] > 0:
        size = config["blur"]
        smoothed = cv2.GaussianBlur(gray, (size, size), 0)

    edges = edge_map(smoothed, config["edge"])

    binary = apply_threshold(
        edges,
        config["threshold"],
        config["fixed_value"],
        config["block_size"],
        config["c_value"],
    )

    closing_size = (config["se_width"], config["se_height"])
    refined = morphological_opening(
        morphological_closing(binary, closing_size, config["se_shape"]),
        config["open_size"],
        "rect",
    )

    if config["fill_holes"]:
        refined = fill_holes(refined)

    components = extract_connected_components(refined)
    candidates = filter_plate_candidates(
        components, gray.shape, return_components=True
    )

    if config["ranking"] == "score":
        ranked = rank_plate_candidates(
            candidates,
            edge_map=edges,
            target_aspect=config["target_aspect"],
            aspect_sigma=config["aspect_sigma"],
            edge_weight=config["edge_weight"],
        )
    else:
        ranked = [
            dict(c)
            for c in sorted(candidates, key=lambda c: c["area"], reverse=True)
        ]

    top_k = config["top_k"]
    boxes = [c["box"] for c in ranked[:top_k]] if top_k > 0 else [
        c["box"] for c in ranked
    ]

    return {
        "gray": gray,
        "smoothed": smoothed,
        "edges": edges,
        "binary": binary,
        "refined": refined,
        "candidates": ranked,
        "boxes": boxes,
    }


def pipeline_c(image):
    """
    Pipeline C (final): Sobel-x edges, Otsu, wide closing + opening,
    hole filling, geometry filter, score-ranked top-1 candidate.
    """

    return pipeline_c_stages(image)["boxes"]


def _suppress_overlapping_candidates(candidates, iou_threshold):
    """Keep the highest-scoring candidate from each overlapping group."""

    kept = []
    for candidate in sorted(candidates, key=lambda item: item["score"],
                            reverse=True):
        if all(calculate_iou(candidate["box"], selected["box"])
               <= iou_threshold for selected in kept):
            kept.append(candidate)
    return kept


def pipeline_c_multiscale_stages(
    image, config=None, closing_widths=(9, 17, 25), nms_iou=0.5
):
    """Experimental Pipeline C variant pooling candidates across SE scales.

    The grayscale, smoothing, edge, and threshold stages run once. Closing
    then uses proportional rectangular SEs (9x3, 17x5, 25x7 by default).
    Candidates from every scale are scored together and overlapping boxes
    are suppressed before applying the configured top-k.
    """

    if config is None:
        config = load_final_config()
    if not closing_widths or any(width < 3 or width % 2 == 0
                                 for width in closing_widths):
        raise ValueError("closing_widths must contain positive odd widths >= 3")
    if not 0.0 <= nms_iou <= 1.0:
        raise ValueError("nms_iou must be between 0 and 1")

    gray = _prepare_image(image)
    smoothed = gray
    if config["blur"] > 0:
        size = config["blur"]
        smoothed = cv2.GaussianBlur(gray, (size, size), 0)
    edges = edge_map(smoothed, config["edge"])
    binary = apply_threshold(
        edges,
        config["threshold"],
        config["fixed_value"],
        config["block_size"],
        config["c_value"],
    )

    refined_scales = []
    all_candidates = []
    for width in closing_widths:
        height = max(3, (width // 4) | 1)
        refined = morphological_opening(
            morphological_closing(binary, (width, height), config["se_shape"]),
            config["open_size"],
            "rect",
        )
        if config["fill_holes"]:
            refined = fill_holes(refined)
        refined_scales.append(refined)

        components = extract_connected_components(refined)
        candidates = filter_plate_candidates(
            components, gray.shape, return_components=True
        )
        if config["ranking"] == "score":
            ranked = rank_plate_candidates(
                candidates,
                edge_map=edges,
                target_aspect=config["target_aspect"],
                aspect_sigma=config["aspect_sigma"],
                edge_weight=config["edge_weight"],
            )
        else:
            ranked = [
                dict(candidate)
                for candidate in sorted(candidates,
                                        key=lambda item: item["area"],
                                        reverse=True)
            ]
            for candidate in ranked:
                candidate["score"] = float(candidate["area"])
        for candidate in ranked:
            candidate["scale_width"] = width
        all_candidates.extend(ranked)

    candidates = _suppress_overlapping_candidates(all_candidates, nms_iou)
    top_k = config["top_k"]
    selected = candidates[:top_k] if top_k > 0 else candidates
    return {
        "gray": gray,
        "smoothed": smoothed,
        "edges": edges,
        "binary": binary,
        "refined": np.maximum.reduce(refined_scales),
        "refined_scales": refined_scales,
        "candidates": candidates,
        "boxes": [candidate["box"] for candidate in selected],
    }


def pipeline_c_multiscale(image):
    """Return boxes from the experimental multi-scale Pipeline C variant."""

    return pipeline_c_multiscale_stages(image)["boxes"]


def get_detector(method_name):
    """Return a detector function by its name."""

    detectors = {
        "baseline1": baseline_global_threshold,
        "baseline2": baseline_otsu_opening,
        "pipeline_a": pipeline_a,
        "pipeline_b": pipeline_b,
        "pipeline_c": pipeline_c,
        "pipeline_c_multiscale": pipeline_c_multiscale,
        "final": pipeline_c,
    }

    if method_name not in detectors:
        raise ValueError(f"Unknown method: {method_name}")

    return detectors[method_name]
