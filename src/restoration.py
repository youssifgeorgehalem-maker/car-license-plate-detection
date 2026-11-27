
import cv2
import numpy as np

from src.metrics import calculate_mse, calculate_psnr


def add_gaussian_noise(image, mean=0, sigma=10):
    """Add controlled Gaussian noise to an image."""

    image_float = image.astype(np.float32)

    noise = np.random.normal(
        mean,
        sigma,
        image.shape
    )

    noisy = image_float + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.02):
    """Add controlled salt-and-pepper noise."""

    noisy = image.copy()

    number_of_pixels = int(amount * image.shape[0] * image.shape[1])

    # Salt pixels
    coordinates = (
        np.random.randint(0, image.shape[0], number_of_pixels),
        np.random.randint(0, image.shape[1], number_of_pixels)
    )

    noisy[coordinates] = 255

    # Pepper pixels
    coordinates = (
        np.random.randint(0, image.shape[0], number_of_pixels),
        np.random.randint(0, image.shape[1], number_of_pixels)
    )

    noisy[coordinates] = 0

    return noisy


def gaussian_denoising(image, kernel_size=5):
    """Reduce noise using Gaussian filtering."""

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )


def median_denoising(image, kernel_size=3):
    """Reduce impulse noise using median filtering."""

    return cv2.medianBlur(image, kernel_size)


def compare_restoration(original, restored):
    """Calculate restoration quality metrics."""

    return {
        "MSE": calculate_mse(original, restored),
        "PSNR": calculate_psnr(original, restored)
    }
