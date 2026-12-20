"""Development-only comparison of fixed and multi-scale Pipeline C.

Uses a deterministic 20% validation subset from the existing development
split, plus the remaining development images for context. Never loads the
held-out test split.

Run from the repository root:
    python experiments/multiscale_pipeline.py
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_dataset_records, load_dataset_split  # noqa: E402
from src.evaluate import (  # noqa: E402
    calculate_detection_summary,
    evaluate_dataset,
)
from src.pipeline import (  # noqa: E402
    FINAL_CONFIG,
    pipeline_c_multiscale,
    pipeline_c_stages,
)

SEED = 28104
IOU_THRESHOLD = 0.5
RESULTS = ROOT / "experiments" / "results"


def _single_scale(width):
    config = dict(FINAL_CONFIG)
    config["se_width"] = width
    config["se_height"] = max(3, (width // 4) | 1)

    def detector(image):
        return pipeline_c_stages(image, config)["boxes"]

    return detector


def _summary_rows(records, subset_name, methods):
    summary_rows = []
    per_image_rows = []
    for method_name, detector in methods:
        start = time.perf_counter()
        results = evaluate_dataset(records, detector, IOU_THRESHOLD)
        elapsed_ms = 1000 * (time.perf_counter() - start) / len(records)
        summary = calculate_detection_summary(results)
        precision, recall = summary["precision"], summary["recall"]
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        matched_ious = [iou for row in results for iou in row["matched_ious"]]
        summary_rows.append({
            "subset": subset_name,
            "images": len(records),
            "method": method_name,
            "mean_iou_all_gt": round(summary["mean_iou"], 4),
            "mean_iou_matched_only": round(
                float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": summary["true_positives"],
            "fp": summary["false_positives"],
            "fn": summary["false_negatives"],
            "time_ms_per_image": round(elapsed_ms, 2),
        })
        for result in results:
            n_gt = len(result["ground_truth_boxes"])
            per_image_rows.append({
                "subset": subset_name,
                "method": method_name,
                "image": result["image_name"],
                "n_gt": n_gt,
                "n_pred": len(result["predicted_boxes"]),
                "tp": result["true_positives"],
                "fp": result["false_positives"],
                "fn": result["false_negatives"],
                "iou_per_image": round(
                    result["iou_sum"] / n_gt if n_gt else 0.0, 4),
            })
        row = summary_rows[-1]
        print(f"{subset_name:>10} | {method_name:<20} "
              f"F1 {row['f1']:.4f} P {row['precision']:.4f} "
              f"R {row['recall']:.4f} IoU {row['mean_iou_all_gt']:.4f} "
              f"{row['time_ms_per_image']:.1f} ms/image")
    return summary_rows, per_image_rows


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", path.relative_to(ROOT))


def main():
    dev_names, _ = load_dataset_split(ROOT / "dataset_split.json")
    records = get_dataset_records(
        dev_names, ROOT / "data" / "images", ROOT / "data" / "annotations")
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(records))
    validation_count = int(np.ceil(0.20 * len(records)))
    validation = [records[i] for i in indices[:validation_count]]
    development = [records[i] for i in indices[validation_count:]]

    methods = [("pipeline_c", lambda image: pipeline_c_stages(image)["boxes"])]
    methods.extend((f"closing_{width}x{max(3, (width // 4) | 1)}",
                    _single_scale(width)) for width in (9, 17, 25))
    methods.append(("pipeline_c_multiscale", pipeline_c_multiscale))

    summary_rows, per_image_rows = [], []
    for subset_name, subset in (("validation", validation),
                                ("development_remainder", development)):
        summaries, per_images = _summary_rows(subset, subset_name, methods)
        summary_rows.extend(summaries)
        per_image_rows.extend(per_images)

    RESULTS.mkdir(parents=True, exist_ok=True)
    _write_csv(RESULTS / "multiscale_dev_comparison.csv", summary_rows)
    _write_csv(RESULTS / "multiscale_dev_per_image.csv", per_image_rows)
    print(f"Fixed split: {len(development)} development remainder / "
          f"{len(validation)} validation (seed {SEED}); test split untouched.")


if __name__ == "__main__":
    main()
