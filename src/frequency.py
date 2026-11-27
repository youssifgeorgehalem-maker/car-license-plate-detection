
import cv2
import numpy as np


def apply_fft(gray):
    """Calculate the shifted 2D Fourier Transform."""

    gray_float = np.float32(gray)

    fft = np.fft.fft2(gray_float)

    return np.fft.fftshift(fft)


def _create_frequency_mask(shape, radius, high_pass=False):
    """Create a circular low-pass or high-pass mask."""

    rows, cols = shape

    center_row = rows // 2
    center_col = cols // 2

    y, x = np.ogrid[:rows, :cols]

    distance = np.sqrt(
        (x - center_col) ** 2 +
        (y - center_row) ** 2
    )

    mask = distance <= radius

    if high_pass:
        mask = ~mask

    return mask.astype(np.float32)


def _apply_frequency_mask(gray, radius, high_pass=False):
    """Apply a frequency mask and reconstruct the image."""

    fft = apply_fft(gray)

    mask = _create_frequency_mask(
        gray.shape,
        radius,
        high_pass
    )

    filtered_fft = fft * mask

    reconstructed = np.fft.ifft2(
        np.fft.ifftshift(filtered_fft)
    )

    reconstructed = np.abs(reconstructed)

    return np.clip(
        reconstructed,
        0,
        255
    ).astype(np.uint8)


def apply_low_pass_filter(gray, radius=30):
    """Keep low frequencies and reduce high-frequency details."""

    return _apply_frequency_mask(
        gray,
        radius,
        high_pass=False
    )


def apply_high_pass_filter(gray, radius=30):
    """Keep high frequencies and reduce low-frequency information."""

    return _apply_frequency_mask(
        gray,
        radius,
        high_pass=True
    )


def display_frequency_spectrum(gray):
    """Return a normalized Fourier magnitude spectrum."""

    fft = apply_fft(gray)

    magnitude = np.log1p(np.abs(fft))

    return cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)
