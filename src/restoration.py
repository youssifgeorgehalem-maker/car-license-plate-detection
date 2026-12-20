import cv2
import numpy as np

from src.metrics import calculate_mse, calculate_psnr


# ============================================================
# 1. IMAGE VALIDATION
# ============================================================

def _validate_image(image):
    if image is None:
        raise ValueError("Image must not be None.")

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError("Image must be a 2D grayscale image.")

    if image.size == 0:
        raise ValueError("Image must not be empty.")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    return image


def _validate_kernel(kernel_size, minimum=1):
    if (
        not isinstance(kernel_size, int)
        or kernel_size < minimum
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            f"Kernel size must be an odd integer >= {minimum}"
        )


def _rng(random_state=None):
    """Create a reproducible random generator."""
    return np.random.default_rng(random_state)


# ============================================================
# 2. NOISE GENERATION
# ============================================================

def add_gaussian_noise(image, mean=0, sigma=10, random_state=None):
    """
    Add Gaussian noise.

    Formula:
    Noisy Image = Original Image + Gaussian Noise
    """
    image = _validate_image(image)

    if sigma < 0:
        raise ValueError("Sigma must be non-negative.")

    generator = _rng(random_state)

    noise = generator.normal(
        mean,
        sigma,
        image.shape
    )

    noisy = image.astype(np.float32) + noise

    return np.clip(
        np.rint(noisy), 0, 255
    ).astype(np.uint8)


def add_salt_pepper_noise(
    image,
    amount=0.02,
    salt_vs_pepper=0.5,
    random_state=None
):
    """
    Add Salt and Pepper noise.

    Salt = 255
    Pepper = 0

    amount: percentage of affected pixels.
    """
    image = _validate_image(image)

    if not 0 <= amount <= 1:
        raise ValueError("Amount must be between 0 and 1.")

    if not 0 <= salt_vs_pepper <= 1:
        raise ValueError(
            "salt_vs_pepper must be between 0 and 1."
        )

    noisy = image.copy()
    generator = _rng(random_state)

    total_pixels = image.size
    number_of_pixels = int(round(amount * total_pixels))

    salt_count = int(round(number_of_pixels * salt_vs_pepper))
    pepper_count = number_of_pixels - salt_count

    indices = generator.permutation(total_pixels)

    flat = noisy.reshape(-1)

    flat[indices[:salt_count]] = 255

    flat[
        indices[salt_count:salt_count + pepper_count]
    ] = 0

    return noisy


def add_speckle_noise(image, variance=0.04, random_state=None):
    """
    Add multiplicative Speckle noise.

    Formula:
    Noisy = Image + Image * Noise
    """
    image = _validate_image(image)

    if variance < 0:
        raise ValueError("Variance must be non-negative.")

    generator = _rng(random_state)

    noise = generator.normal(
        0,
        np.sqrt(variance),
        image.shape
    )

    noisy = image.astype(np.float32) * (1 + noise)

    return np.clip(
        np.rint(noisy), 0, 255
    ).astype(np.uint8)


def add_poisson_noise(image, peak=30.0, random_state=None):
    """
    Add signal-dependent Poisson noise.

    Higher peak generally means lower relative noise.
    """
    image = _validate_image(image)

    if peak <= 0:
        raise ValueError("Peak must be greater than zero.")

    generator = _rng(random_state)

    scaled = image.astype(np.float64) / 255.0 * peak

    noisy = generator.poisson(scaled).astype(np.float64)

    noisy = noisy / peak * 255.0

    return np.clip(
        np.rint(noisy), 0, 255
    ).astype(np.uint8)


# ============================================================
# 3. NUMPY SLIDING WINDOW
# ============================================================

def _sliding_windows(image, kernel_size):
    """
    Extract local windows using NumPy.

    Reflection padding is used at image boundaries.
    """
    image = _validate_image(image)

    _validate_kernel(kernel_size)

    pad = kernel_size // 2

    padded = np.pad(
        image,
        ((pad, pad), (pad, pad)),
        mode="reflect"
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kernel_size, kernel_size)
    )

    return windows


# ============================================================
# 4. NUMPY RESTORATION FILTERS
# ============================================================

def mean_denoising_numpy(image, kernel_size=3):
    """Mean filter implemented using NumPy."""

    windows = _sliding_windows(image, kernel_size)

    result = windows.mean(axis=(-2, -1))

    return np.clip(
        np.rint(result), 0, 255
    ).astype(np.uint8)


def median_denoising_numpy(image, kernel_size=3):
    """Median filter implemented using NumPy."""

    windows = _sliding_windows(image, kernel_size)

    result = np.median(
        windows,
        axis=(-2, -1)
    )

    return np.clip(
        np.rint(result), 0, 255
    ).astype(np.uint8)


def max_denoising_numpy(image, kernel_size=3):
    """Maximum filter - useful for pepper noise."""

    windows = _sliding_windows(image, kernel_size)

    return windows.max(
        axis=(-2, -1)
    ).astype(np.uint8)


def min_denoising_numpy(image, kernel_size=3):
    """Minimum filter - useful for salt noise."""

    windows = _sliding_windows(image, kernel_size)

    return windows.min(
        axis=(-2, -1)
    ).astype(np.uint8)


def midpoint_denoising_numpy(image, kernel_size=3):
    """
    Midpoint filter.

    Formula:
    (Maximum + Minimum) / 2
    """

    windows = _sliding_windows(
        image, kernel_size
    ).astype(np.float32)

    maximum = windows.max(axis=(-2, -1))

    minimum = windows.min(axis=(-2, -1))

    result = (maximum + minimum) / 2.0

    return np.clip(
        np.rint(result), 0, 255
    ).astype(np.uint8)


def alpha_trimmed_mean_numpy(
    image,
    kernel_size=3,
    d=2
):
    """
    Alpha-trimmed mean filter.

    d = total number of removed lowest and highest values.
    d must be even.
    """

    _validate_kernel(kernel_size)

    total = kernel_size * kernel_size

    if d < 0 or d >= total or d % 2 != 0:
        raise ValueError(
            "d must be even and smaller than kernel_size squared."
        )

    windows = _sliding_windows(
        image, kernel_size
    )

    ordered = np.sort(
        windows,
        axis=-1
    ).reshape(
        windows.shape[0],
        windows.shape[1],
        total
    )

    trim = d // 2

    if trim > 0:
        ordered = ordered[:, :, trim:total - trim]

    result = ordered.mean(axis=-1)

    return np.clip(
        np.rint(result), 0, 255
    ).astype(np.uint8)


# ============================================================
# 5. OPENCV REFERENCE FILTERS
# ============================================================

def gaussian_denoising(image, kernel_size=5, sigma=0):
    """Gaussian smoothing using OpenCV."""

    image = _validate_image(image)

    _validate_kernel(kernel_size)

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        borderType=cv2.BORDER_REFLECT_101
    )


def median_denoising(image, kernel_size=3):
    """
    Median filtering using OpenCV.

    Reflect-padding first makes the border handling identical to the
    NumPy sliding-window version (cv2.medianBlur itself replicates
    border pixels).
    """

    image = _validate_image(image)

    _validate_kernel(kernel_size, minimum=3)

    pad = kernel_size // 2
    padded = np.pad(image, pad, mode="reflect")
    filtered = cv2.medianBlur(padded, kernel_size)

    return filtered[pad:-pad, pad:-pad]


def mean_denoising(image, kernel_size=3):
    """Mean filtering using OpenCV."""

    image = _validate_image(image)

    _validate_kernel(kernel_size)

    return cv2.blur(
        image,
        (kernel_size, kernel_size),
        borderType=cv2.BORDER_REFLECT_101
    )


# ============================================================
# 6. IMAGE QUALITY METRICS
# ============================================================

def compare_restoration(original, restored):
    """
    Calculate MSE and PSNR.

    MSE: Mean Squared Error
    PSNR: Peak Signal-to-Noise Ratio
    """

    original = _validate_image(original)

    restored = _validate_image(restored)

    if original.shape != restored.shape:
        raise ValueError(
            "Images must have the same dimensions."
        )

    mse = calculate_mse(
        original,
        restored
    )

    psnr = calculate_psnr(
        original,
        restored
    )

    return {
        "MSE": float(mse),
        "PSNR": float(psnr)
    }


def evaluate_denoising(original, noisy, filters):
    """
    Evaluate multiple denoising filters.

    filters example:
    {
        "Mean 3x3": lambda img: mean_denoising_numpy(img, 3),
        "Median 3x3": lambda img: median_denoising_numpy(img, 3)
    }
    """

    original = _validate_image(original)

    noisy = _validate_image(noisy)

    if original.shape != noisy.shape:
        raise ValueError(
            "Original and noisy images must have the same dimensions."
        )

    results = []

    for name, filter_function in filters.items():

        restored = filter_function(noisy)

        metrics = compare_restoration(
            original,
            restored
        )

        results.append({
            "method": name,
            "MSE": metrics["MSE"],
            "PSNR": metrics["PSNR"]
        })

    return results
