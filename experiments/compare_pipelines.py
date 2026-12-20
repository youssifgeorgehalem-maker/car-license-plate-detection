"""
Run Baselines 1 & 2 and Pipelines A, B, C on the development set and log results.
"""

import csv
import datetime
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import get_dataset_records, load_dataset_split
from src.evaluate import calculate_detection_summary, evaluate_dataset
from src.pipeline import get_detector

METHODS = ["baseline1", "baseline2", "pipeline_a", "pipeline_b", "pipeline_c"]


def compare_all(
    images_dir="data/images",
    annotations_dir="data/annotations",
    split_path="dataset_split.json",
    log_path="experiments/experiment_log.csv",
):
    """Evaluate all methods on the development split and append to experiment_log.csv."""
    dev_images, _ = load_dataset_split(split_path)
    records = get_dataset_records(dev_images, images_dir, annotations_dir)

    file_exists = os.path.exists(log_path)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "run_id", "date", "author", "pipeline", "stage",
                "method", "parameters", "seed", "time_sec", "mean_iou",
                "precision", "recall"
            ])

        for idx, method_name in enumerate(METHODS, start=1):
            detector = get_detector(method_name)
            t0 = time.perf_counter()
            results = evaluate_dataset(records, detector, iou_threshold=0.5)
            elapsed = time.perf_counter() - t0
            summary = calculate_detection_summary(results)

            writer.writerow([
                f"run_{idx:03d}",
                datetime.date.today().isoformat(),
                "Kiro",
                method_name,
                "full",
                method_name,
                "default",
                42,
                f"{elapsed:.3f}",
                f"{summary['mean_iou']:.4f}",
                f"{summary['precision']:.4f}",
                f"{summary['recall']:.4f}",
            ])
            print(
                f"{method_name:12s} | IoU: {summary['mean_iou']:.4f} | "
                f"P: {summary['precision']:.4f} | R: {summary['recall']:.4f} | "
                f"Time: {elapsed:.2f}s"
            )


if __name__ == "__main__":
    compare_all()
