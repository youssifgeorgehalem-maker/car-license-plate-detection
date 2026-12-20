import cv2
import numpy as np


def _as_gray_uint8(image):
    """Return a grayscale uint8 image from a grayscale or BGR input."""
    if image is None:
        raise ValueError("image must not be None")

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim != 2:
        raise ValueError("image must be a 2D grayscale or 3D BGR image")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    return image


def to_grayscale(image):
    """Convert a BGR image to grayscale; leave grayscale input unchanged."""
    return _as_gray_uint8(image)


# ---------------------------------------------------------------------------
# Point transformations
# ---------------------------------------------------------------------------

def negative_transform(gray):
    """Apply the negative transformation: s = 255 - r."""
    gray = _as_gray_uint8(gray)
    return 255 - gray


def log_transform(gray, c=None):
    """Apply log transformation and scale the result to uint8."""
    gray = _as_gray_uint8(gray).astype(np.float32)
    if c is None:
        c = 255.0 / np.log1p(255.0)
    result = c * np.log1p(gray)
    return np.clip(result, 0, 255).astype(np.uint8)


def gamma_transform(gray, gamma=1.0, c=1.0):
    """Apply power-law transformation: s = c * (r / 255) ** gamma * 255."""
    gray = _as_gray_uint8(gray).astype(np.float32)
    if gamma <= 0:
        raise ValueError("gamma must be greater than zero")
    result = c * np.power(gray / 255.0, gamma) * 255.0
    return np.clip(result, 0, 255).astype(np.uint8)


def contrast_stretching(gray, low_percentile=1, high_percentile=99):
    """Stretch selected intensity percentiles to the full [0, 255] range."""
    gray = _as_gray_uint8(gray)
    if not 0 <= low_percentile < high_percentile <= 100:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")

    low, high = np.percentile(gray, [low_percentile, high_percentile])
    if high <= low:
        return gray.copy()

    stretched = (gray.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization_numpy(gray):
    """Perform global histogram equalization using NumPy only."""
    gray = _as_gray_uint8(gray)
    histogram = np.bincount(gray.ravel(), minlength=256)
    cdf = histogram.cumsum()

    nonzero = cdf[cdf > 0]
    if nonzero.size == 0 or nonzero[-1] == nonzero[0]:
        return gray.copy()

    cdf_min = nonzero[0]
    denominator = gray.size - cdf_min
    if denominator <= 0:
        return gray.copy()

    lut = np.round((cdf - cdf_min) * 255.0 / denominator)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]


def equalize_histogram(gray):
    """Apply OpenCV global histogram equalization."""
    return cv2.equalizeHist(_as_gray_uint8(gray))


def apply_clahe(gray, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply Contrast Limited Adaptive Histogram Equalization."""
    gray = _as_gray_uint8(gray)
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )
    return clahe.apply(gray)


def adjust_brightness_contrast(gray, alpha=1.0, beta=0):
    """Adjust contrast (alpha) and brightness (beta)."""
    return cv2.convertScaleAbs(_as_gray_uint8(gray), alpha=alpha, beta=beta)


def calculate_histogram(gray):
    """Return a 256-bin intensity histogram."""
    return np.bincount(_as_gray_uint8(gray).ravel(), minlength=256)


# ---------------------------------------------------------------------------
# Spatial filtering: NumPy implementations use reflection at image borders.
# ---------------------------------------------------------------------------

def convolve2d_numpy(gray, kernel):
    """
    Apply a 2D kernel using NumPy and reflection padding.

    This implementation performs correlation (the kernel is not flipped).
    For symmetric smoothing and Laplacian kernels, correlation and
    convolution produce the same result.
    """
    gray = _as_gray_uint8(gray).astype(np.float32)
    kernel = np.asarray(kernel, dtype=np.float32)

    if kernel.ndim != 2 or any(size % 2 == 0 for size in kernel.shape):
        raise ValueError("kernel must be 2D with odd dimensions")

    pad_y, pad_x = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(
        gray,
        ((pad_y, pad_y), (pad_x, pad_x)),
        mode="reflect"
    )
    output = np.zeros_like(gray, dtype=np.float32)

    for row in range(kernel.shape[0]):
        for col in range(kernel.shape[1]):
            output += (
                kernel[row, col]
                * padded[row:row + gray.shape[0],
                         col:col + gray.shape[1]]
            )

    return output


def mean_filter_numpy(gray, kernel_size=3):
    """Apply a mean filter using NumPy with reflection border handling."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd number")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    kernel /= kernel.size
    result = convolve2d_numpy(gray, kernel)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def gaussian_kernel(kernel_size=5, sigma=1.0):
    """Create a normalized 2D Gaussian kernel."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd number")
    if sigma <= 0:
        raise ValueError("sigma must be greater than zero")

    axis = np.arange(kernel_size, dtype=np.float32) - kernel_size // 2
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_filter_numpy(gray, kernel_size=5, sigma=1.0):
    """Apply a Gaussian filter using the NumPy convolution implementation."""
    kernel = gaussian_kernel(kernel_size, sigma)
    result = convolve2d_numpy(gray, kernel)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def gaussian_smoothing(gray, kernel_size=5, sigma=0):
    """Apply Gaussian smoothing using OpenCV."""
    gray = _as_gray_uint8(gray)
    return cv2.GaussianBlur(
        gray,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        borderType=cv2.BORDER_REFLECT_101
    )


def mean_smoothing(gray, kernel_size=3):
    """Apply mean smoothing using OpenCV."""
    gray = _as_gray_uint8(gray)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    kernel /= kernel.size
    return cv2.filter2D(
        gray,
        -1,
        kernel,
        borderType=cv2.BORDER_REFLECT_101
    )


def median_smoothing(gray, kernel_size=3):
    """
    Apply median smoothing using OpenCV.

    The image is reflect-padded first so the border handling is identical
    to the NumPy sliding-window version (cv2.medianBlur itself always
    replicates border pixels).
    """
    gray = _as_gray_uint8(gray)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("median kernel_size must be odd and at least 3")
    pad = kernel_size // 2
    padded = np.pad(gray, pad, mode="reflect")
    filtered = cv2.medianBlur(padded, kernel_size)
    return filtered[pad:-pad, pad:-pad]


# ---------------------------------------------------------------------------
# Sharpening
# ---------------------------------------------------------------------------

def laplacian_sharpen_numpy(gray, amount=1.0):
    """Sharpen an image using a NumPy 4-neighbour Laplacian."""
    gray = _as_gray_uint8(gray)
    laplacian_kernel = np.array(
        [[0, -1, 0],
         [-1, 4, -1],
         [0, -1, 0]],
        dtype=np.float32
    )
    laplacian = convolve2d_numpy(gray, laplacian_kernel)
    sharpened = gray.astype(np.float32) + amount * laplacian
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)


def laplacian_sharpen(gray, amount=1.0):
    """Sharpen an image using OpenCV's Laplacian operator."""
    gray = _as_gray_uint8(gray)
    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_32F,
        ksize=1,
        borderType=cv2.BORDER_REFLECT_101
    )
    sharpened = gray.astype(np.float32) + amount * laplacian
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)


def gradient_sharpen(gray, amount=1.0):
    """Sharpen using Sobel gradient magnitude computed by OpenCV."""
    gray = _as_gray_uint8(gray)
    gx = cv2.Sobel(
        gray, cv2.CV_32F, 1, 0, ksize=3,
        borderType=cv2.BORDER_REFLECT_101
    )
    gy = cv2.Sobel(
        gray, cv2.CV_32F, 0, 1, ksize=3,
        borderType=cv2.BORDER_REFLECT_101
    )
    magnitude = cv2.magnitude(gx, gy)
    sharpened = gray.astype(np.float32) + amount * magnitude
    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)
