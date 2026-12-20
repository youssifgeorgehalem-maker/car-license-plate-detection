import sys
import csv
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.restoration import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_speckle_noise,
    add_poisson_noise,
    mean_denoising_numpy,
    median_denoising_numpy,
    alpha_trimmed_mean_numpy,
    gaussian_denoising,
    median_denoising,
    compare_restoration,
)

from src.frequency import (
    apply_low_pass_filter,
    apply_gaussian_low_pass,
    apply_butterworth_low_pass,
)


OUTPUT_DIR = ROOT / "experiments" / "results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_SEED = 42


def load_dataset_images(limit=30):
    """Load grayscale images from data/images."""
    image_dir = ROOT / "data" / "images"

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Dataset image folder not found: {image_dir}"
        )

    paths = sorted(
        list(image_dir.glob("*.jpg")) +
        list(image_dir.glob("*.jpeg")) +
        list(image_dir.glob("*.png"))
    )

    images = []

    for path in paths[:limit]:
        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is not None:
            images.append((path.name, image))

    if not images:
        raise RuntimeError(
            "No readable images found in data/images."
        )

    return images


def get_noise_functions():
    """Return named noise generators with reproducible settings."""
    return {
        "Gaussian": lambda image: add_gaussian_noise(
            image, sigma=15, random_state=RANDOM_SEED
        ),
        "Salt_Pepper": lambda image: add_salt_pepper_noise(
            image, amount=0.05, random_state=RANDOM_SEED
        ),
        "Speckle": lambda image: add_speckle_noise(
            image, variance=0.04, random_state=RANDOM_SEED
        ),
        "Poisson": lambda image: add_poisson_noise(
            image, peak=30, random_state=RANDOM_SEED
        ),
    }


def get_restoration_filters(kernel_size):
    """Return filters for comparison."""
    return {
        f"Mean_NumPy_{kernel_size}x{kernel_size}":
            lambda image: mean_denoising_numpy(
                image, kernel_size
            ),

        f"Median_NumPy_{kernel_size}x{kernel_size}":
            lambda image: median_denoising_numpy(
                image, kernel_size
            ),

        f"AlphaTrim_NumPy_{kernel_size}x{kernel_size}":
            lambda image: alpha_trimmed_mean_numpy(
                image, kernel_size, d=2
            ),

        f"Gaussian_OpenCV_{kernel_size}x{kernel_size}":
            lambda image: gaussian_denoising(
                image, kernel_size
            ),

        f"Median_OpenCV_{kernel_size}x{kernel_size}":
            lambda image: median_denoising(
                image, kernel_size
            ),
    }


def run_restoration_experiments(images):
    """Compare denoising filters for each noise model."""
    rows = []

    noise_functions = get_noise_functions()

    for image_name, original in images:

        for noise_name, noise_function in noise_functions.items():

            noisy = noise_function(original)

            for kernel_size in [3, 5, 7]:

                filters = get_restoration_filters(
                    kernel_size
                )

                for method_name, filter_function in filters.items():

                    start_time = time.perf_counter()

                    restored = filter_function(noisy)

                    elapsed = time.perf_counter() - start_time

                    metrics = compare_restoration(
                        original,
                        restored
                    )

                    rows.append({
                        "image": image_name,
                        "noise": noise_name,
                        "method": method_name,
                        "kernel_size": kernel_size,
                        "MSE": metrics["MSE"],
                        "PSNR": metrics["PSNR"],
                        "time_seconds": elapsed,
                        "random_seed": RANDOM_SEED,
                    })

    return rows


def run_frequency_experiments(images):
    """Compare frequency-domain low-pass filters."""
    rows = []

    frequency_filters = {
        "Ideal_LPF": lambda image: apply_low_pass_filter(
            image, radius=30
        ),

        "Gaussian_LPF": lambda image: apply_gaussian_low_pass(
            image, cutoff=30
        ),

        "Butterworth_LPF": lambda image: apply_butterworth_low_pass(
            image, cutoff=30, order=2
        ),
    }

    for image_name, original in images:

        for method_name, filter_function in frequency_filters.items():

            start_time = time.perf_counter()

            restored = filter_function(original)

            elapsed = time.perf_counter() - start_time

            metrics = compare_restoration(
                original,
                restored
            )

            rows.append({
                "image": image_name,
                "method": method_name,
                "MSE": metrics["MSE"],
                "PSNR": metrics["PSNR"],
                "time_seconds": elapsed,
            })

    return rows


def save_csv(rows, filename):
    """Save experiment results as CSV."""
    if not rows:
        print(f"No results to save: {filename}")
        return

    output_path = OUTPUT_DIR / filename

    fieldnames = list(rows[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)

    print(f"Saved results: {output_path}")


def main():
    print("Loading dataset images...")

    images = load_dataset_images(limit=30)

    print(f"Loaded {len(images)} images.")

    print("\nRunning restoration experiments...")

    restoration_results = run_restoration_experiments(
        images
    )

    save_csv(
        restoration_results,
        "nader_restoration_results.csv"
    )

    print("\nRunning frequency experiments...")

    frequency_results = run_frequency_experiments(
        images
    )

    save_csv(
        frequency_results,
        "nader_frequency_results.csv"
    )

    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()
