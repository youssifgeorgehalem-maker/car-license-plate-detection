"""
Evaluate Baseline 1 and Baseline 2 on the DEVELOPMENT set.

Uses the single matching/metric implementation in src/evaluate.py.
MeanIoU_GTallGT is the project primary definition (unmatched GT boxes
count 0); MeanIoU_matchedOnly is reported alongside for transparency
(it answers "when we do find the plate, how tight is the box?").

Run from the repository root:
    python experiments/evaluate_baselines.py
"""

import csv
import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import get_dataset_records, load_dataset_split  # noqa: E402
from src.evaluate import calculate_detection_summary, evaluate_dataset  # noqa: E402
from src.pipeline import (
    baseline_global_threshold,  # noqa: E402
    baseline_otsu_opening,
)


def main():
    project_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".."))
    images_dir = os.path.join(project_dir, "data", "images")
    annotations_dir = os.path.join(project_dir, "data", "annotations")
    split_path = os.path.join(project_dir, "dataset_split.json")

    development_images, test_images = load_dataset_split(split_path)
    print("Development images:", len(development_images))
    print("Test images reserved for final evaluation:", len(test_images))

    records = get_dataset_records(
        development_images, images_dir, annotations_dir)

    methods = {
        "Global Threshold 127": baseline_global_threshold,
        "Otsu + 3x3 Opening": baseline_otsu_opening,
    }

    rows = []
    for method_name, method in methods.items():
        results = evaluate_dataset(records, method, iou_threshold=0.5)
        summary = calculate_detection_summary(results)
        precision, recall = summary["precision"], summary["recall"]
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        matched = [iou for r in results for iou in r["matched_ious"]]
        matched_iou = sum(matched) / len(matched) if matched else 0.0

        print(f"\n{method_name}")
        print(f"  TP={summary['true_positives']} FP={summary['false_positives']} "
              f"FN={summary['false_negatives']}")
        print(f"  Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}")
        print(f"  MeanIoU(all-GT)={summary['mean_iou']:.4f} "
              f"MeanIoU(matched only)={matched_iou:.4f}")

        rows.append({
            "Method": method_name,
            "TP": summary["true_positives"],
            "FP": summary["false_positives"],
            "FN": summary["false_negatives"],
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1": round(f1, 4),
            "MeanIoU_allGT": round(summary["mean_iou"], 4),
            "MeanIoU_matchedOnly": round(matched_iou, 4),
        })

    output_path = os.path.join(
        project_dir, "experiments", "baseline_results.csv")
    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
