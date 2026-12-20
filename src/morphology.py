"""Morphology stage: refinement of binary masks and object measurement.

Owner: Bassent (Segmentation, Morphology and Evaluation).

Binary images in this file are uint8 with values 0 (background) and 255
(foreground), except inside the *_numpy functions where bool arrays are used.

Border handling (identical in the NumPy and the OpenCV versions):
    erosion  - pixels outside the image count as foreground (so the image
               border does not erode objects that touch it)
    dilation - pixels outside the image count as background
Structuring elements (SE) must have odd sizes and be symmetric; the anchor
is the centre.
"""

import cv2
import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------------
# Structuring elements
# --------------------------------------------------------------------------

_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def structuring_element(shape="rect", width=3, height=None):
    """
    Build a structuring element (uint8, values 0/1).

    shape : "rect" | "ellipse" | "cross"
    width, height : size in pixels (height defaults to width).
    """

    if height is None:
        height = width

    if shape not in _SHAPES:
        raise ValueError(f"Unknown structuring element shape: {shape}")

    return cv2.getStructuringElement(_SHAPES[shape], (width, height))


def _as_kernel(kernel_size, shape):
    """Accept an int, a (w, h) tuple, or a ready-made kernel array."""

    if isinstance(kernel_size, np.ndarray):
        return kernel_size.astype(np.uint8)

    if isinstance(kernel_size, (tuple, list)):
        return structuring_element(shape, kernel_size[0], kernel_size[1])

    return structuring_element(shape, kernel_size, kernel_size)


# --------------------------------------------------------------------------
# Original functions (OpenCV versions) - old calls still work unchanged,
# the new optional `shape` argument selects the structuring element shape.
# --------------------------------------------------------------------------

def morphological_opening(binary, kernel_size=3, shape="rect"):
    """
    Remove small foreground noise using morphological opening
    (erosion followed by dilation).
    """

    kernel = _as_kernel(kernel_size, shape)

    return cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )


def morphological_closing(binary, kernel_size=3, shape="rect"):
    """
    Connect nearby foreground regions using morphological closing
    (dilation followed by erosion).
    """

    kernel = _as_kernel(kernel_size, shape)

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


def filter_plate_candidates(
    components,
    image_shape,
    min_width_fraction=0.03,
    min_height_fraction=0.015,
    min_area=20,
    min_aspect=1.2,
    max_aspect=8.0,
    return_components=False
):
    """
    Filter components using basic plate geometry.

    The defaults are the original initial constraints; they are now
    arguments so the experiments can tune them on the development set.
    With return_components=True the component dicts are returned instead of
    only their boxes (needed to rank candidates afterwards).
    """

    image_height, image_width = image_shape[:2]

    candidates = []

    for component in components:

        width = component["width"]
        height = component["height"]
        area = component["area"]

        if height == 0:
            continue

        aspect_ratio = width / height

        if (
            width >= image_width * min_width_fraction
            and height >= image_height * min_height_fraction
            and area >= min_area
            and min_aspect <= aspect_ratio <= max_aspect
        ):
            candidates.append(
                component if return_components else component["box"]
            )

    return candidates


# --------------------------------------------------------------------------
# New: hole filling, boundary extraction, candidate ranking
# --------------------------------------------------------------------------

def fill_holes(binary):
    """
    Fill holes (background regions not connected to the image border).

    Library version (SciPy). Background connectivity is 4.
    """

    filled = ndimage.binary_fill_holes(binary > 0)

    return filled.astype(np.uint8) * 255


def boundary_extraction(binary, kernel_size=3, shape="rect"):
    """Boundary = image minus its erosion (keeps only the object outline)."""

    kernel = _as_kernel(kernel_size, shape)
    eroded = cv2.erode(binary, kernel)

    return cv2.subtract(binary, eroded)


def select_top_candidates(components, count=1, key="area"):
    """
    Keep the `count` best components, ranked by `key` (largest first).

    A license plate photo normally contains one plate, so keeping only the
    best-ranked candidate removes most false positives.
    """

    ranked = sorted(components, key=lambda c: c[key], reverse=True)

    return [component["box"] for component in ranked[:count]]


def rank_plate_candidates(
    components,
    edge_map=None,
    target_aspect=3.2,
    aspect_sigma=0.6,
    edge_weight=0.5,
):
    """
    Rank plate candidates with a vectorised NumPy score (Youssef).

        score = area * fill_ratio * aspect_gaussian
                * (edge_weight + edge_density)

    fill_ratio = area / (width * height); aspect_gaussian =
    exp(-(log(aspect / target_aspect))^2 / (2 * aspect_sigma^2)) with
    aspect = width / height (dev-set ground-truth plates average about
    98x35 px, aspect ~2.8-3.2); edge_density = mean edge response inside
    the box (plates contain dense character edges). Ranking by raw area
    alone was the largest dev-set failure mode (58/303 images had the
    correct plate among the candidates but a larger non-plate blob won),
    so area is kept but shape/edge evidence can outvote it.

    Returns copies of the component dicts sorted by descending score,
    each with a "score" entry added.
    """

    if not components:
        return []

    areas = np.array([c["area"] for c in components], dtype=np.float64)
    widths = np.array([c["width"] for c in components], dtype=np.float64)
    heights = np.array([c["height"] for c in components], dtype=np.float64)

    aspects = widths / np.maximum(heights, 1.0)
    fill_ratios = areas / np.maximum(widths * heights, 1.0)

    aspect_gaussian = np.exp(
        -((np.log(aspects / target_aspect)) ** 2) / (2.0 * aspect_sigma ** 2)
    )

    if edge_map is not None:
        edge_densities = np.array([
            float(edge_map[c["box"][1]:c["box"][3],
                           c["box"][0]:c["box"][2]].mean()) / 255.0
            if c["height"] > 0 and c["width"] > 0 else 0.0
            for c in components
        ])
    else:
        edge_densities = np.zeros(len(components), dtype=np.float64)

    scores = (
        areas * fill_ratios * aspect_gaussian
        * (edge_weight + edge_densities)
    )

    ranked = []
    for component, score in zip(components, scores):
        ranked_component = dict(component)
        ranked_component["score"] = float(score)
        ranked.append(ranked_component)

    ranked.sort(key=lambda c: c["score"], reverse=True)

    return ranked


# --------------------------------------------------------------------------
# NumPy implementations (written by us, checked against OpenCV / SciPy)
# --------------------------------------------------------------------------

def _check_kernel(kernel):
    """The NumPy morphology functions need odd-sized kernels."""

    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("Structuring element sizes must be odd.")


def erode_numpy(binary, kernel):
    """
    Binary erosion from scratch.

    A pixel stays foreground only if EVERY pixel under the structuring
    element's 1-entries is foreground. Outside the image counts as
    foreground (same as OpenCV).

    binary: uint8 0/255, kernel: array of 0/1. Returns uint8 0/255.
    """

    _check_kernel(kernel)

    foreground = binary > 0
    kernel_height, kernel_width = kernel.shape
    pad_y, pad_x = kernel_height // 2, kernel_width // 2

    padded = np.pad(
        foreground, ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant", constant_values=True
    )

    height, width = foreground.shape
    result = np.ones_like(foreground)

    for dy in range(kernel_height):
        for dx in range(kernel_width):
            if kernel[dy, dx]:
                result &= padded[dy:dy + height, dx:dx + width]

    return result.astype(np.uint8) * 255


def dilate_numpy(binary, kernel):
    """
    Binary dilation from scratch.

    A pixel becomes foreground if AT LEAST ONE pixel under the structuring
    element's 1-entries is foreground. Outside the image counts as
    background (same as OpenCV).

    binary: uint8 0/255, kernel: array of 0/1. Returns uint8 0/255.
    """

    _check_kernel(kernel)

    foreground = binary > 0
    kernel_height, kernel_width = kernel.shape
    pad_y, pad_x = kernel_height // 2, kernel_width // 2

    padded = np.pad(
        foreground, ((pad_y, pad_y), (pad_x, pad_x)),
        mode="constant", constant_values=False
    )

    height, width = foreground.shape
    result = np.zeros_like(foreground)

    for dy in range(kernel_height):
        for dx in range(kernel_width):
            if kernel[dy, dx]:
                result |= padded[dy:dy + height, dx:dx + width]

    return result.astype(np.uint8) * 255


def opening_numpy(binary, kernel):
    """Opening = erosion then dilation (removes small objects)."""

    return dilate_numpy(erode_numpy(binary, kernel), kernel)


def closing_numpy(binary, kernel):
    """Closing = dilation then erosion (fills small gaps)."""

    return erode_numpy(dilate_numpy(binary, kernel), kernel)


def fill_holes_numpy(binary):
    """
    Hole filling from scratch (morphological reconstruction).

    1. Start from a marker made of the background pixels on the image
       border.
    2. Repeatedly dilate the marker with a 3x3 cross, but only inside the
       background (conditional dilation) until nothing changes. The marker
       now holds all background connected to the border.
    3. Background NOT reached by the marker is a hole -> make it foreground.
    """

    foreground = binary > 0
    background = ~foreground

    marker = np.zeros_like(foreground)
    marker[0, :] = background[0, :]
    marker[-1, :] = background[-1, :]
    marker[:, 0] = background[:, 0]
    marker[:, -1] = background[:, -1]

    cross = structuring_element("cross", 3)

    while True:
        grown = dilate_numpy(marker.astype(np.uint8) * 255, cross) > 0
        grown &= background

        if np.array_equal(grown, marker):
            break

        marker = grown

    holes = background & ~marker

    return (foreground | holes).astype(np.uint8) * 255
