"""Segmentation stage: thresholding, edge detection and candidate boxes.

Owner: Bassent (Segmentation, Morphology and Evaluation).

The first half of the file is the original library-based code (used by the
baselines and pipelines). The second half adds what the project spec asks
for in Phase 3: NumPy implementations written by us (Otsu, Sobel) that are
checked against OpenCV, plus extra edge detectors and adaptive thresholding
for the ablation studies.

Border handling for every neighbourhood operation in this file:
reflection without repeating the edge pixel (np.pad mode="reflect"), which
is identical to OpenCV's default BORDER_REFLECT_101.
"""

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Original functions (library versions) - API unchanged
# --------------------------------------------------------------------------

def fixed_threshold(gray, threshold=127):
    """
    Apply fixed global thresholding.

    This is our required Baseline 1.
    """

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return binary


def otsu_threshold(gray):
    """
    Apply Otsu automatic thresholding.

    This will be used in Baseline 2.
    """

    threshold_value, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def gradient_magnitude(gray):
    """
    Calculate image gradient magnitude using Sobel operators.
    """

    gray = gray.astype(np.float32)

    gradient_x = cv2.Sobel(
        gray,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gradient_y = cv2.Sobel(
        gray,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(gradient_x, gradient_y)

    magnitude = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return magnitude.astype(np.uint8)


def segment_edges(gray, threshold=50):
    """
    Convert gradient magnitude into a binary edge mask.
    """

    magnitude = gradient_magnitude(gray)

    _, edges = cv2.threshold(
        magnitude,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return edges


def generate_candidate_boxes(binary, min_area=20):
    """
    Extract bounding boxes from connected foreground components.
    """

    number_of_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    boxes = []

    for i in range(1, number_of_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            boxes.append(
                (x, y, x + width, y + height)
            )

    return boxes


# --------------------------------------------------------------------------
# NumPy implementations (written by us, checked against OpenCV)
# --------------------------------------------------------------------------

def otsu_threshold_numpy(gray):
    """
    Otsu's method written from scratch with NumPy.

    Input : uint8 grayscale image (0-255).
    Output: (threshold t, binary uint8 image with values 0/255).

    Idea: try every threshold t. Pixels <= t form class 0, pixels > t form
    class 1. Pick the t that maximises the between-class variance

        sigma_b^2(t) = (mu_T * w0 - mu0_cum)^2 / (w0 * (1 - w0))

    where w0 is the fraction of pixels in class 0, mu0_cum the cumulative
    mean up to t and mu_T the mean of the whole image.
    """

    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    probability = histogram / histogram.sum()

    levels = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(probability)                 # P(class 0) for each t
    mu0_cum = np.cumsum(probability * levels)   # cumulative mean
    mu_total = mu0_cum[-1]

    denominator = w0 * (1.0 - w0)
    valid = denominator > 0                     # skip t with an empty class

    between_variance = np.zeros(256, dtype=np.float64)
    between_variance[valid] = (
        (mu_total * w0[valid] - mu0_cum[valid]) ** 2 / denominator[valid]
    )

    threshold = int(np.argmax(between_variance))   # first maximum wins

    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)

    return threshold, binary


def _reflect_pad(image, pad):
    """Pad with reflection (no edge repeat) = OpenCV BORDER_REFLECT_101."""

    return np.pad(image, pad, mode="reflect")


def _correlate3x3(image, kernel):
    """
    3x3 correlation with reflect padding, written with array shifts.

    Output size = (N - F + 2P) / S + 1 = (N - 3 + 2) / 1 + 1 = N, so the
    output has the same size as the input.
    """

    image = image.astype(np.float64)
    padded = _reflect_pad(image, 1)
    height, width = image.shape

    result = np.zeros_like(image)

    for dy in range(3):
        for dx in range(3):
            weight = kernel[dy, dx]
            if weight != 0:
                result += weight * padded[dy:dy + height, dx:dx + width]

    return result


SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)


def sobel_numpy(gray):
    """
    Sobel gradients written from scratch with NumPy.

    Returns (gradient_x, gradient_y, magnitude) as float64 arrays.
    gradient_x responds to vertical edges (intensity changes left-right),
    which is exactly what a license plate (many characters) has a lot of.
    """

    gradient_x = _correlate3x3(gray, SOBEL_X)
    gradient_y = _correlate3x3(gray, SOBEL_Y)
    magnitude = np.sqrt(gradient_x ** 2 + gradient_y ** 2)

    return gradient_x, gradient_y, magnitude


# --------------------------------------------------------------------------
# Extra segmentation methods used in the experiments / ablations
# --------------------------------------------------------------------------

def _to_uint8(values):
    """Min-max normalise a float array to uint8 0-255."""

    values = np.abs(values)
    maximum = values.max()

    if maximum == 0:
        return np.zeros(values.shape, dtype=np.uint8)

    return (values / maximum * 255.0).astype(np.uint8)


def vertical_edge_map(gray):
    """|Sobel-x| scaled to uint8: strong where there are vertical edges."""

    gradient_x = cv2.Sobel(
        gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3
    )

    return _to_uint8(gradient_x)


def laplacian_of_gaussian(gray, sigma=1.5):
    """
    Laplacian of Gaussian: smooth with a Gaussian, then take the Laplacian.

    Returns |response| scaled to uint8. Responds to edges in every direction.
    """

    kernel_size = int(2 * round(3 * sigma) + 1)

    smoothed = cv2.GaussianBlur(
        gray.astype(np.float32), (kernel_size, kernel_size), sigma
    )

    response = cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3)

    return _to_uint8(response)


def edge_map(gray, method="sobel_x"):
    """
    Return an edge-strength image (uint8) using the chosen operator.

    method: "sobel_x" | "sobel" | "prewitt" | "roberts" | "log"
    """

    if method == "sobel_x":
        return vertical_edge_map(gray)

    if method == "sobel":
        return gradient_magnitude(gray)

    if method == "log":
        return laplacian_of_gaussian(gray)

    gray32 = gray.astype(np.float32)

    if method == "prewitt":
        kernel_x = np.array([[-1, 0, 1]] * 3, dtype=np.float32)
        kernel_y = kernel_x.T
    elif method == "roberts":
        kernel_x = np.array([[1, 0], [0, -1]], dtype=np.float32)
        kernel_y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    else:
        raise ValueError(f"Unknown edge method: {method}")

    gradient_x = cv2.filter2D(gray32, cv2.CV_32F, kernel_x)
    gradient_y = cv2.filter2D(gray32, cv2.CV_32F, kernel_y)

    return _to_uint8(cv2.magnitude(gradient_x, gradient_y))


def apply_threshold(image, method="otsu", fixed_value=127,
                    block_size=31, c_value=-5):
    """
    Threshold a uint8 image with one of three methods.

    "global"   : fixed threshold (fixed_value)
    "otsu"     : automatic global threshold from the histogram
    "adaptive" : local Gaussian-weighted mean over block_size x block_size,
                 minus c_value (negative c_value keeps only pixels clearly
                 brighter than their neighbourhood)

    Returns a binary uint8 image with values 0/255.
    """

    if method == "global":
        return fixed_threshold(image, fixed_value)

    if method == "otsu":
        return otsu_threshold(image)

    if method == "adaptive":
        return cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c_value
        )

    raise ValueError(f"Unknown threshold method: {method}")


# --------------------------------------------------------------------------
# NumPy implementations with ZERO padding (owner: Kerillos, Data/Baselines)
# Deliberately different border handling from Bassent's reflect-padded
# versions above: outside the image counts as 0. Verified against OpenCV
# with BORDER_CONSTANT in experiments/kiro_examples.py.
# --------------------------------------------------------------------------

def convolve2d_zero_padding_numpy(image, kernel):
    """
    2D correlation in NumPy with zero padding (owner: Kerillos).

    Output size follows (N - F + 2P) / S + 1 with S = 1 and P = F // 2,
    so the output has the same size as the input.
    """

    image = np.asarray(image)
    kernel = np.asarray(kernel, dtype=np.float64)

    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("image and kernel must be 2D")

    pad_h, pad_w = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(
        image.astype(np.float64),
        ((pad_h, pad_h), (pad_w, pad_w)),
        mode="constant",
    )

    output = np.zeros(image.shape, dtype=np.float64)
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            window = padded[row:row + kernel.shape[0],
                            col:col + kernel.shape[1]]
            output[row, col] = np.sum(window * kernel)

    return output


def erosion_zero_padding_numpy(binary, kernel_size=3):
    """
    Binary erosion in NumPy with zero padding (owner: Kerillos).

    A pixel stays foreground only if every pixel under the square
    structuring element is foreground; outside counts as background.
    """

    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd")

    binary = np.asarray(binary)
    pad = kernel_size // 2
    padded = np.pad(
        binary > 0,
        ((pad, pad), (pad, pad)),
        mode="constant",
        constant_values=False,
    )

    output = np.zeros(binary.shape, dtype=np.uint8)
    for row in range(binary.shape[0]):
        for col in range(binary.shape[1]):
            window = padded[row:row + kernel_size, col:col + kernel_size]
            if np.all(window):
                output[row, col] = 255

    return output
