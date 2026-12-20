"""
Final test-set evaluation (run ONCE, after the configuration is frozen).

Evaluates Baseline 1, Baseline 2, Pipelines A/B and the final Pipeline C
on the held-out test split, writes per-image and summary CSVs to
experiments/results/, and performs the failure categorisation of the
final pipeline (correct / ranking / partial / weak / wrong-blob / none)
with stage figures for the worst cases.

Validate the machinery on the development split first:
    python experiments/evaluate_test.py --split development \
        --output-prefix dev_check
Then run the real evaluation exactly once:
    python experiments/evaluate_test.py --split test
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import get_dataset_records, load_dataset_split  # noqa: E402
from src.evaluate import (  # noqa: E402
    calculate_detection_summary,
    evaluate_dataset,
)
from src.metrics import calculate_iou  # noqa: E402
from src.pipeline import get_detector, pipeline_c_stages  # noqa: E402

METHODS = ["baseline1", "baseline2", "pipeline_a", "pipeline_b", "pipeline_c"]


def per_image_rows(method, results):
    rows = []
    for result in results:
        n_gt = len(result["ground_truth_boxes"])
        rows.append({
            "method": method,
            "image": result["image_name"],
            "tp": result["true_positives"],
            "fp": result["false_positives"],
            "fn": result["false_negatives"],
            "n_gt": n_gt,
            "n_pred": len(result["predicted_boxes"]),
            "iou_sum": round(result["iou_sum"], 4),
            "iou_per_image": round(result["iou_sum"] / n_gt, 4) if n_gt else 0.0,
            "matched_ious": ";".join(f"{v:.4f}" for v in result["matched_ious"]),
        })
    return rows


def summary_row(method, results, elapsed_ms_per_image):
    summary = calculate_detection_summary(results)
    precision, recall = summary["precision"], summary["recall"]
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    per_image_iou = np.array([
        r["iou_sum"] / max(1, len(r["ground_truth_boxes"])) for r in results
    ])
    matched = [iou for r in results for iou in r["matched_ious"]]
    return {
        "method": method,
        "images": len(results),
        "time_ms_per_image": round(elapsed_ms_per_image, 2),
        "mean_iou_allGT": round(summary["mean_iou"], 4),
        "mean_iou_matched_only": round(
            float(np.mean(matched)) if matched else 0.0, 4),
        "per_image_iou_mean": round(float(np.mean(per_image_iou)), 4),
        "per_image_iou_std": round(float(np.std(per_image_iou)), 4),
        "per_image_iou_best": round(float(np.max(per_image_iou)), 4),
        "per_image_iou_worst": round(float(np.min(per_image_iou)), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": summary["true_positives"],
        "fp": summary["false_positives"],
        "fn": summary["false_negatives"],
    }


def categorise(records, detector_stages):
    """
    Failure categories for the final pipeline.

    ranking_failure: a candidate with IoU>=0.5 exists but is not top-1.
    partial:         top-1 IoU in [0.25, 0.5).
    weak_overlap:    top-1 IoU in (0, 0.25).
    wrong_blob_only: candidates exist but none overlaps any GT plate.
    no_candidates:   geometry filter rejected everything.
    correct:         top-1 IoU >= 0.5.
    """

    rows = []
    for record in records:
        stages = detector_stages(record["image"])
        boxes = stages["boxes"]
        candidates = stages["candidates"]
        gt_boxes = record["boxes"]

        def best_iou(box):
            if box is None or not gt_boxes:
                return 0.0
            return max(calculate_iou(box, gt) for gt in gt_boxes)

        top_iou = best_iou(boxes[0]) if boxes else 0.0
        candidate_ious = [best_iou(c["box"]) for c in candidates]
        best_candidate_iou = max(candidate_ious) if candidate_ious else 0.0

        if not candidates:
            category = "no_candidates"
        elif top_iou >= 0.5:
            category = "correct"
        elif best_candidate_iou >= 0.5:
            category = "ranking_failure"
        elif top_iou >= 0.25:
            category = "partial_box"
        elif top_iou > 0:
            category = "weak_overlap"
        else:
            category = "wrong_blob_only"

        rows.append({
            "image": record["image_name"],
            "category": category,
            "top1_iou": round(float(top_iou), 4),
            "best_candidate_iou": round(float(best_candidate_iou), 4),
            "n_candidates": len(candidates),
            "n_gt": len(gt_boxes),
        })
    return rows


def save_failure_figures(records, failure_rows, output_dir, count=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    by_name = {r["image_name"]: r for r in records}
    worst = sorted(failure_rows, key=lambda r: r["top1_iou"])[:count]

    for row in worst:
        record = by_name[row["image"]]
        stages = pipeline_c_stages(record["image"])
        rgb = cv2.cvtColor(record["image"], cv2.COLOR_BGR2RGB)
        for (x1, y1, x2, y2) in record["boxes"]:
            cv2.rectangle(rgb, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 255, 0), 2)
        for (x1, y1, x2, y2) in stages["boxes"]:
            cv2.rectangle(rgb, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 0, 255), 2)

        panels = [
            ("input + GT(green)/pred(red)", rgb),
            ("smoothed", stages["smoothed"]),
            ("Sobel-x edges", stages["edges"]),
            ("binary (Otsu)", stages["binary"]),
            ("after morphology", stages["refined"]),
        ]
        figure, axes = plt.subplots(1, len(panels), figsize=(18, 3.5))
        for axis, (title, panel) in zip(axes, panels):
            axis.imshow(panel, cmap=None if panel.ndim == 3 else "gray")
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        figure.suptitle(
            f"{row['image']} category={row['category']} "
            f"top1IoU={row['top1_iou']}", fontsize=10)
        figure.tight_layout()
        name = Path(row["image"]).stem
        figure.savefig(output_dir / f"failure_{name}.png", dpi=110)
        plt.close(figure)

    return [r["image"] for r in worst]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test",
                        choices=["test", "development"])
    parser.add_argument("--output-prefix", default=None,
                        help="Output basename prefix (default: test_evaluation "
                             "for test split, dev_check for development).")
    args = parser.parse_args()

    if args.output_prefix is None:
        args.output_prefix = (
            "test_evaluation" if args.split == "test" else "dev_check")

    dev_names, test_names = load_dataset_split(REPO_ROOT / "dataset_split.json")
    names = test_names if args.split == "test" else dev_names
    records = get_dataset_records(
        names, REPO_ROOT / "data" / "images", REPO_ROOT / "data" / "annotations")
    print(f"Split: {args.split}  images: {len(records)}")

    results_dir = REPO_ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_per_image = []
    summaries = []
    for method in METHODS:
        start = time.perf_counter()
        results = evaluate_dataset(records, get_detector(method), 0.5)
        elapsed = time.perf_counter() - start
        summary = summary_row(method, results, 1000 * elapsed / len(records))
        summaries.append(summary)
        all_per_image.extend(per_image_rows(method, results))
        print(f"{method:<12} IoU(allGT)={summary['mean_iou_allGT']:.4f} "
              f"P={summary['precision']:.4f} R={summary['recall']:.4f} "
              f"F1={summary['f1']:.4f} "
              f"per-image IoU {summary['per_image_iou_mean']:.3f} "
              f"+- {summary['per_image_iou_std']:.3f} "
              f"(best {summary['per_image_iou_best']:.3f}, "
              f"worst {summary['per_image_iou_worst']:.3f})")

    summary_path = results_dir / f"{args.output_prefix}_summary.csv"
    with open(summary_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print("Saved", summary_path)

    per_image_path = results_dir / f"{args.output_prefix}_per_image.csv"
    with open(per_image_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_per_image[0].keys()))
        writer.writeheader()
        writer.writerows(all_per_image)
    print("Saved", per_image_path)

    # Failure categorisation for the final pipeline.
    failure_rows = categorise(records, pipeline_c_stages)
    failure_path = results_dir / f"{args.output_prefix}_failure_analysis.csv"
    with open(failure_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(failure_rows[0].keys()))
        writer.writeheader()
        writer.writerows(failure_rows)
    print("Saved", failure_path)

    from collections import Counter
    print("Failure categories:", dict(Counter(r["category"] for r in failure_rows)))

    if args.split == "test":
        figure_dir = REPO_ROOT / "experiments" / "figures" / "test_failures"
        worst_names = save_failure_figures(records, failure_rows, figure_dir, 20)
        print("Worst-20 stage figures saved to", figure_dir)
        print("Worst images:", worst_names)


if __name__ == "__main__":
    main()
