"""
Additional experiment studies (development set only).

Detection studies (pipelines, smoothing kernel, enhancement, ranking)
append rows to the shared experiments/experiment_log.csv using the same
schema as experiments/bassant_experiments.py. Restoration and frequency
studies are image-quality experiments (MSE/PSNR, no boxes), so their
per-configuration aggregates are saved to experiments/results/.

Studies:
    pipelines     baselines + Pipelines A/B/C(final)     - Kerillos
    smoothing     final pipeline with blur 3 / 5 / 7     - Youssef
    enhancement   final pipeline with none/equalize/
                  CLAHE/gamma preprocessing              - Youssef
    ranking       area-only vs score ranking (top-1)     - Youssef
    restoration   4 noises x 8 filters x kernels 3/5, PSNR table - Nader
    frequency     spatial vs ideal/Butterworth/Gaussian LPF,
                  D0 = 10/30/60, PSNR table              - Nader
    robustness    final pipeline at 3 noise levels x 3 seeds
                  (Gaussian + salt-and-pepper, dev subset) - Youssef

Run from the repository root, e.g.:
    python experiments/additional_studies.py --studies pipelines smoothing
"""

import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    add_controlled_noise,
    get_dataset_records,
    load_dataset_split,
)
from src.enhancement import (  # noqa: E402
    apply_clahe,
    equalize_histogram,
    gamma_transform,
    to_grayscale,
)
from src.evaluate import (  # noqa: E402
    calculate_detection_summary,
    evaluate_dataset,
    evaluate_noise_robustness,
)
from src.frequency import (  # noqa: E402
    apply_butterworth_low_pass,
    apply_gaussian_low_pass,
    apply_low_pass_filter,
)
from src.pipeline import FINAL_CONFIG, get_detector, pipeline_c_stages  # noqa: E402
from src.restoration import (  # noqa: E402
    add_gaussian_noise,
    add_poisson_noise,
    add_salt_pepper_noise,
    add_speckle_noise,
    alpha_trimmed_mean_numpy,
    compare_restoration,
    gaussian_denoising,
    max_denoising_numpy,
    mean_denoising_numpy,
    median_denoising,
    median_denoising_numpy,
    midpoint_denoising_numpy,
    min_denoising_numpy,
)

SEED = 42
IOU_THRESHOLD = 0.5
RESULTS_DIR = REPO_ROOT / "experiments" / "results"
LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"

LOG_COLUMNS = [
    "run_id", "date", "author", "pipeline", "stage", "method", "parameters",
    "seed", "images", "time_per_image_ms", "mean_iou", "precision",
    "recall", "f1", "tp", "fp", "fn", "psnr", "mse",
]


def load_dev_records():
    dev_images, _ = load_dataset_split(REPO_ROOT / "dataset_split.json")
    return get_dataset_records(
        dev_images,
        REPO_ROOT / "data" / "images",
        REPO_ROOT / "data" / "annotations",
    )


def next_run_id(log_path, records_counters):
    if not log_path.exists():
        return 1
    with open(log_path, newline="") as file:
        return sum(1 for _ in csv.DictReader(file)) + 1


def append_rows(rows):
    """Append detection-study rows to the shared experiment log."""
    if not rows:
        return
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def detection_row(run_number, author, pipeline_name, stage, method,
                  parameters, records, detector):
    start = time.perf_counter()
    results = evaluate_dataset(records, detector, IOU_THRESHOLD)
    elapsed = time.perf_counter() - start
    summary = calculate_detection_summary(results)
    precision, recall = summary["precision"], summary["recall"]
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "run_id": f"X-{run_number:03d}",
        "date": date.today().isoformat(),
        "author": author,
        "pipeline": pipeline_name,
        "stage": stage,
        "method": method,
        "parameters": json.dumps(parameters, sort_keys=True, default=str),
        "seed": SEED,
        "images": len(records),
        "time_per_image_ms": round(1000 * elapsed / len(records), 2),
        "mean_iou": round(summary["mean_iou"], 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": summary["true_positives"],
        "fp": summary["false_positives"],
        "fn": summary["false_negatives"],
        "psnr": "",
        "mse": "",
    }


def quality_row(run_number, stage, method, parameters, images, seed,
                mean_psnr, mean_mse, time_per_image_ms=""):
    """Represent an image-quality run in the shared log without detection metrics."""
    return {
        "run_id": f"X-{run_number:03d}",
        "date": date.today().isoformat(),
        "author": "Nader",
        "pipeline": "restoration/frequency",
        "stage": stage,
        "method": method,
        "parameters": json.dumps(parameters, sort_keys=True, default=str),
        "seed": seed,
        "images": images,
        "time_per_image_ms": time_per_image_ms,
        "mean_iou": "",
        "precision": "",
        "recall": "",
        "f1": "",
        "tp": "",
        "fp": "",
        "fn": "",
        "psnr": mean_psnr,
        "mse": mean_mse,
    }


def config_with(**changes):
    config = dict(FINAL_CONFIG)
    config.update(changes)
    return config


def save_csv(rows, filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")
    return path


# --------------------------------------------------------------------------
# Studies
# --------------------------------------------------------------------------

def study_pipelines(records, run_number):
    rows = []
    for method in ("baseline1", "baseline2", "pipeline_a", "pipeline_b", "pipeline_c"):
        row = detection_row(
            run_number, "Kerillos", method, "full pipeline", method,
            {"method": method}, records, get_detector(method),
        )
        run_number += 1
        rows.append(row)
        print(f"{row['run_id']} | {method:<12} IoU {row['mean_iou']:.3f} "
              f"P {row['precision']:.3f} R {row['recall']:.3f} F1 {row['f1']:.3f}")
    append_rows(rows)
    return run_number


def study_smoothing(records, run_number):
    rows = []
    for blur in (3, 5, 7):
        config = config_with(blur=blur)

        def detector(image, config=config):
            return pipeline_c_stages(image, config)["boxes"]

        row = detection_row(
            run_number, "Youssef", "pipeline_c", "smoothing kernel",
            f"gaussian blur {blur}", {"blur": blur}, records, detector,
        )
        run_number += 1
        rows.append(row)
        print(f"{row['run_id']} | blur {blur} IoU {row['mean_iou']:.3f} "
              f"F1 {row['f1']:.3f}")
    append_rows(rows)
    return run_number


def study_enhancement(records, run_number):
    preprocessors = {
        "none": lambda gray: gray,
        "histogram_equalization": equalize_histogram,
        "clahe": lambda gray: apply_clahe(gray, clip_limit=2.0),
        "gamma_1.5": lambda gray: gamma_transform(gray, gamma=1.5),
    }
    rows = []
    for name, func in preprocessors.items():
        def detector(image, func=func):
            gray = func(to_grayscale(image))
            return pipeline_c_stages(gray)["boxes"]

        row = detection_row(
            run_number, "Youssef", "pipeline_c", "enhancement preprocessing",
            name, {"preprocessing": name}, records, detector,
        )
        run_number += 1
        rows.append(row)
        print(f"{row['run_id']} | enhancement {name:<24} IoU {row['mean_iou']:.3f} "
              f"F1 {row['f1']:.3f}")
    append_rows(rows)
    return run_number


def study_ranking(records, run_number):
    rows = []
    for ranking in ("area", "score"):
        config = config_with(ranking=ranking)

        def detector(image, config=config):
            return pipeline_c_stages(image, config)["boxes"]

        row = detection_row(
            run_number, "Youssef", "pipeline_c", "candidate ranking",
            f"{ranking} ranking", {"ranking": ranking}, records, detector,
        )
        run_number += 1
        rows.append(row)
        print(f"{row['run_id']} | ranking {ranking:<6} IoU {row['mean_iou']:.3f} "
              f"P {row['precision']:.3f} R {row['recall']:.3f} F1 {row['f1']:.3f}")
    append_rows(rows)
    return run_number


def study_restoration(records, run_number):
    # Dev-only subset (first 20 dev records in split order).
    subset = records[:20]
    noises = {
        "gaussian_sigma15": lambda img: add_gaussian_noise(
            img, sigma=15, random_state=SEED),
        "salt_pepper_0.05": lambda img: add_salt_pepper_noise(
            img, amount=0.05, random_state=SEED),
        "speckle_var0.04": lambda img: add_speckle_noise(
            img, variance=0.04, random_state=SEED),
        "poisson_peak30": lambda img: add_poisson_noise(
            img, peak=30, random_state=SEED),
    }
    filter_factories = {
        "mean_numpy": lambda k: (
            lambda img: mean_denoising_numpy(img, k)),
        "median_numpy": lambda k: (
            lambda img: median_denoising_numpy(img, k)),
        "gaussian_cv": lambda k: (
            lambda img: gaussian_denoising(img, k)),
        "median_cv": lambda k: (
            lambda img: median_denoising(img, k)),
        "alpha_trimmed_numpy": lambda k: (
            lambda img: alpha_trimmed_mean_numpy(img, k, d=2)),
        "max_numpy": lambda k: (
            lambda img: max_denoising_numpy(img, k)),
        "min_numpy": lambda k: (
            lambda img: min_denoising_numpy(img, k)),
        "midpoint_numpy": lambda k: (
            lambda img: midpoint_denoising_numpy(img, k)),
    }

    rows = []
    log_rows = []
    for noise_name, noise_fn in noises.items():
        noisy_images = [
            (record["image_name"], to_grayscale(record["image"]))
            for record in subset
        ]
        noisy_images = [
            (name, noise_fn(gray)) for name, gray in noisy_images
        ]

        # Identity (no restoration) reference row.
        mses, psnrs = [], []
        for (name, noisy), record in zip(noisy_images, subset):
            metrics = compare_restoration(
                to_grayscale(record["image"]), noisy)
            mses.append(metrics["MSE"])
            psnrs.append(metrics["PSNR"])
        row = {
            "noise": noise_name, "filter": "none (noisy input)",
            "kernel_size": 0, "images": len(subset),
            "mean_mse": round(float(np.mean(mses)), 3),
            "mean_psnr": round(float(np.mean(psnrs)), 3),
            "std_psnr": round(float(np.std(psnrs)), 3),
            "seed": SEED,
        }
        rows.append(row)
        log_rows.append(quality_row(
            run_number, "restoration", "none (noisy input)",
            {"noise": noise_name, "kernel_size": 0}, len(subset), SEED,
            row["mean_psnr"], row["mean_mse"]))
        run_number += 1
        print(f"{noise_name:<18} none            PSNR "
              f"{np.mean(psnrs):.2f} dB")

        for kernel_size in (3, 5):
            for filter_name, factory in filter_factories.items():
                func = factory(kernel_size)
                mses, psnrs = [], []
                start = time.perf_counter()
                for (name, noisy), record in zip(noisy_images, subset):
                    restored = func(noisy)
                    metrics = compare_restoration(
                        to_grayscale(record["image"]), restored)
                    mses.append(metrics["MSE"])
                    psnrs.append(metrics["PSNR"])
                elapsed_ms = 1000 * (time.perf_counter() - start) / len(subset)
                row = {
                    "noise": noise_name, "filter": filter_name,
                    "kernel_size": kernel_size, "images": len(subset),
                    "mean_mse": round(float(np.mean(mses)), 3),
                    "mean_psnr": round(float(np.mean(psnrs)), 3),
                    "std_psnr": round(float(np.std(psnrs)), 3),
                    "seed": SEED,
                }
                rows.append(row)
                log_rows.append(quality_row(
                    run_number, "restoration", filter_name,
                    {"noise": noise_name, "kernel_size": kernel_size},
                    len(subset), SEED, row["mean_psnr"], row["mean_mse"],
                    round(elapsed_ms, 2)))
                run_number += 1
                print(f"{noise_name:<18} {filter_name:<18} k={kernel_size} "
                      f"PSNR {np.mean(psnrs):.2f} dB "
                      f"({time.perf_counter() - start:.1f}s)")

    save_csv(rows, "restoration_study.csv")
    append_rows(log_rows)
    return rows


def study_frequency(records, run_number):
    subset = records[:20]
    rows = []
    log_rows = []
    converters = {
        "noisy_input": lambda img: img,
        "spatial_gaussian3": lambda img: cv2.GaussianBlur(img, (3, 3), 0),
        "spatial_gaussian5": lambda img: cv2.GaussianBlur(img, (5, 5), 0),
    }
    for cutoff in (10, 30, 60):
        converters[f"ideal_lpf_d0={cutoff}"] = (
            lambda img, c=cutoff: apply_low_pass_filter(img, radius=c))
        converters[f"butterworth_lpf_d0={cutoff}"] = (
            lambda img, c=cutoff: apply_butterworth_low_pass(img, cutoff=c, order=2))
        converters[f"gaussian_lpf_d0={cutoff}"] = (
            lambda img, c=cutoff: apply_gaussian_low_pass(img, cutoff=c))

    pairs = []
    for record in subset:
        gray = to_grayscale(record["image"])
        noisy = add_gaussian_noise(gray, sigma=15, random_state=SEED)
        pairs.append((gray, noisy))

    for name, func in converters.items():
        mses, psnrs = [], []
        start = time.perf_counter()
        for gray, noisy in pairs:
            restored = func(noisy)
            metrics = compare_restoration(gray, restored)
            mses.append(metrics["MSE"])
            psnrs.append(metrics["PSNR"])
        elapsed_ms = 1000 * (time.perf_counter() - start) / len(subset)
        row = {
            "method": name, "images": len(subset),
            "mean_mse": round(float(np.mean(mses)), 3),
            "mean_psnr": round(float(np.mean(psnrs)), 3),
            "std_psnr": round(float(np.std(psnrs)), 3),
            "seed": SEED,
        }
        rows.append(row)
        log_rows.append(quality_row(
            run_number, "frequency", name, {"method": name}, len(subset),
            SEED, row["mean_psnr"], row["mean_mse"], round(elapsed_ms, 2)))
        run_number += 1
        print(f"{name:<26} PSNR {np.mean(psnrs):.2f} dB")

    save_csv(rows, "frequency_study.csv")
    append_rows(log_rows)
    return rows


def study_robustness(records):
    # Deterministic dev subset (seed 42 shuffle of dev order).
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(records), size=100, replace=False)
    subset = [records[i] for i in sorted(indices)]
    detector = get_detector("pipeline_c")

    rows = []
    for noise_type in ("gaussian", "salt_and_pepper"):
        summary = evaluate_noise_robustness(
            subset, detector, noise_type=noise_type,
            levels=(0.02, 0.05, 0.10), seeds=(1, 2, 3),
        )
        for level, result in summary.items():
            rows.append({
                "noise_type": noise_type,
                "level": level,
                "images": len(subset),
                "mean_iou_mean_over_seeds": round(result["mean_iou"], 4),
                "mean_iou_std_over_seeds": round(result["std_iou"], 4),
                "runs": ";".join(f"{v:.4f}" for v in result["runs"]),
                "seeds": "1,2,3",
            })
            print(f"robustness {noise_type:<14} level {level}: "
                  f"IoU {result['mean_iou']:.4f} +- {result['std_iou']:.4f}")

    save_csv(rows, "robustness_study.csv")
    return rows


STUDIES = {
    "pipelines": study_pipelines,
    "smoothing": study_smoothing,
    "enhancement": study_enhancement,
    "ranking": study_ranking,
    "restoration": study_restoration,
    "frequency": study_frequency,
    "robustness": study_robustness,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", nargs="+", default=list(STUDIES),
                        choices=list(STUDIES))
    args = parser.parse_args()

    records = load_dev_records()
    print(f"Development images: {len(records)}")
    run_number = next_run_id(LOG_PATH, None)

    for name in args.studies:
        print(f"\n=== study: {name} ===")
        func = STUDIES[name]
        if name in ("pipelines", "smoothing", "enhancement", "ranking"):
            run_number = func(records, run_number)
        elif name in ("restoration", "frequency"):
            run_number = func(records, run_number)
        else:
            func(records)


if __name__ == "__main__":
    main()
