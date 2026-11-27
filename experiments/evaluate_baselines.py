
import os
import sys
import csv

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from src.data import get_sample, load_dataset_split
from src.pipeline import (
    baseline_global_threshold,
    baseline_otsu_opening
)
from src.metrics import calculate_iou


IOU_THRESHOLD = 0.5

def match_boxes(ground_truth, predictions):
    """
    Match predictions to ground-truth boxes using
    greedy one-to-one matching.
    """
    pairs = []

    for gt_index, gt in enumerate(ground_truth):
        for pred_index, pred in enumerate(predictions):
            iou = calculate_iou(gt, pred)
            pairs.append((iou, gt_index, pred_index))

    pairs.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()
    matched_ious = []

    for iou, gt_index, pred_index in pairs:
        if iou < IOU_THRESHOLD:
            break

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)
        matched_ious.append(iou)

    true_positives = len(matched_ious)
    false_positives = len(predictions) - true_positives
    false_negatives = len(ground_truth) - true_positives

    return true_positives, false_positives, false_negatives, matched_ious


def evaluate_method(image_names, images_dir, annotations_dir, method):
    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_ious = []

    for index, image_name in enumerate(image_names, start=1):

        sample = get_sample(
            image_name,
            images_dir,
            annotations_dir
        )

        image = sample["image"]
        ground_truth = sample["boxes"]

        predictions = method(image)

        tp, fp, fn, ious = match_boxes(
            ground_truth,
            predictions
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_ious.extend(ious)

        if index % 50 == 0:
            print(f"Processed {index}/{len(image_names)} images")

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    mean_iou = (
        sum(all_ious) / len(all_ious)
        if all_ious else 0.0
    )

    return {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Mean_IoU": mean_iou
    }


def main():
    project_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )

    images_dir = os.path.join(project_dir, "data", "images")
    annotations_dir = os.path.join(project_dir, "data", "annotations")
    split_path = os.path.join(project_dir, "dataset_split.json")

    development_images, test_images = load_dataset_split(split_path)

    print("Development images:", len(development_images))
    print("Test images reserved for final evaluation:", len(test_images))

    methods = {
        "Global Threshold 127": baseline_global_threshold,
        "Otsu + 3x3 Opening": baseline_otsu_opening
    }

    results = {}

    for method_name, method in methods.items():
        print("\nEvaluating:", method_name)

        results[method_name] = evaluate_method(
            development_images,
            images_dir,
            annotations_dir,
            method
        )

    print("\n========== BASELINE RESULTS ==========")

    for method_name, result in results.items():
        print("\n", method_name)

        for metric, value in result.items():
            if isinstance(value, float):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")

    output_path = os.path.join(
        project_dir,
        "experiments",
        "baseline_results.csv"
    )

    with open(output_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Method", "TP", "FP", "FN",
            "Precision", "Recall", "F1", "Mean_IoU"
        ])

        for method_name, result in results.items():
            writer.writerow([
                method_name,
                result["TP"],
                result["FP"],
                result["FN"],
                result["Precision"],
                result["Recall"],
                result["F1"],
                result["Mean_IoU"]
            ])

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
