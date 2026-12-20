import cv2
import numpy as np
def _validate_image(gray):
    if gray is None:
        raise ValueError("Image must not be None.")

    gray = np.asarray(gray)

    if gray.ndim != 2:
        raise ValueError("Input must be a grayscale image.")

    if gray.size == 0:
        raise ValueError("Image must not be empty.")

    return gray.astype(np.float32)


def apply_fft(gray):
    """Calculate centered 2D Fourier Transform."""
    gray = _validate_image(gray)

    fft = np.fft.fft2(gray)

    return np.fft.fftshift(fft)


def apply_inverse_fft(fft):
    """Reconstruct image from centered Fourier Transform."""
    inverse = np.fft.ifft2(
        np.fft.ifftshift(fft)
    )

    return np.real(inverse)


def display_frequency_spectrum(gray):
    """Calculate normalized log magnitude spectrum."""
    fft = apply_fft(gray)

    magnitude = np.log1p(np.abs(fft))

    return cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)


def create_frequency_distance(shape):
    """Calculate distance of every frequency from spectrum center."""
    rows, cols = shape

    center_y = rows // 2
    center_x = cols // 2

    y, x = np.ogrid[:rows, :cols]

    distance = np.sqrt(
        (x - center_x) ** 2 +
        (y - center_y) ** 2
    )

    return distance


# ============================================================
# IDEAL FILTERS
# ============================================================

def ideal_low_pass_mask(shape, cutoff=30):
    """Keep frequencies inside the cutoff radius."""
    if cutoff <= 0:
        raise ValueError("Cutoff must be positive.")

    distance = create_frequency_distance(shape)

    return (distance <= cutoff).astype(np.float32)


def ideal_high_pass_mask(shape, cutoff=30):
    """Keep frequencies outside the cutoff radius."""
    return 1.0 - ideal_low_pass_mask(shape, cutoff)


# ============================================================
# BUTTERWORTH FILTERS
# ============================================================

def butterworth_low_pass_mask(shape, cutoff=30, order=2):
    """Create Butterworth low-pass mask."""
    if cutoff <= 0 or order < 1:
        raise ValueError("Cutoff must be positive and order >= 1.")

    distance = create_frequency_distance(shape)

    denominator = 1.0 + (distance / cutoff) ** (2 * order)

    return (1.0 / denominator).astype(np.float32)


def butterworth_high_pass_mask(shape, cutoff=30, order=2):
    """Create Butterworth high-pass mask."""
    return 1.0 - butterworth_low_pass_mask(
        shape, cutoff, order
    )


# ============================================================
# GAUSSIAN FILTERS
# ============================================================

def gaussian_low_pass_mask(shape, cutoff=30):
    """Create Gaussian low-pass mask."""
    if cutoff <= 0:
        raise ValueError("Cutoff must be positive.")

    distance = create_frequency_distance(shape)

    mask = np.exp(
        -(distance ** 2) / (2 * cutoff ** 2)
    )

    return mask.astype(np.float32)


def gaussian_high_pass_mask(shape, cutoff=30):
    """Create Gaussian high-pass mask."""
    return 1.0 - gaussian_low_pass_mask(
        shape, cutoff
    )


# ============================================================
# APPLY FREQUENCY FILTER
# ============================================================

def apply_frequency_filter(gray, mask):
    """
    Apply frequency mask and reconstruct filtered image.

    Returns uint8 image.
    """
    gray = _validate_image(gray)

    if mask.shape != gray.shape:
        raise ValueError("Mask and image must have the same shape.")

    fft = apply_fft(gray)

    filtered_fft = fft * mask

    reconstructed = apply_inverse_fft(filtered_fft)

    return np.clip(
        np.rint(reconstructed), 0, 255
    ).astype(np.uint8)


def apply_low_pass_filter(gray, radius=30):
    """Ideal low-pass filter."""
    gray = _validate_image(gray)

    mask = ideal_low_pass_mask(
        gray.shape, radius
    )

    return apply_frequency_filter(gray, mask)


def apply_high_pass_filter(gray, radius=30):
    """Ideal high-pass filter."""
    gray = _validate_image(gray)

    mask = ideal_high_pass_mask(
        gray.shape, radius
    )

    return apply_frequency_filter(gray, mask)


def apply_butterworth_low_pass(gray, cutoff=30, order=2):
    """Apply Butterworth low-pass filter."""
    gray = _validate_image(gray)

    mask = butterworth_low_pass_mask(
        gray.shape, cutoff, order
    )

    return apply_frequency_filter(gray, mask)


def apply_butterworth_high_pass(gray, cutoff=30, order=2):
    """Apply Butterworth high-pass filter."""
    gray = _validate_image(gray)

    mask = butterworth_high_pass_mask(
        gray.shape, cutoff, order
    )

    return apply_frequency_filter(gray, mask)


def apply_gaussian_low_pass(gray, cutoff=30):
    """Apply Gaussian low-pass filter."""
    gray = _validate_image(gray)

    mask = gaussian_low_pass_mask(
        gray.shape, cutoff
    )

    return apply_frequency_filter(gray, mask)


def apply_gaussian_high_pass(gray, cutoff=30):
    """Apply Gaussian high-pass filter."""
    gray = _validate_image(gray)

    mask = gaussian_high_pass_mask(
        gray.shape, cutoff
    )

    return apply_frequency_filter(gray, mask)
