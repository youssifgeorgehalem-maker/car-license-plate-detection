
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.metrics import calculate_iou


def evaluate_image(image_record, detector, iou_threshold=0.5):
    """
    Evaluate one image using one-to-one box matching.

    Ground-truth boxes that are not matched count as missed detections.
    Predictions that are not matched count as false detections.
    """

    image = image_record["image"]
    ground_truth_boxes = image_record["boxes"]

    predicted_boxes = detector(image)

    # Calculate IoU for every possible prediction/ground-truth pair.
    pairs = []

    for pred_index, predicted_box in enumerate(predicted_boxes):
        for gt_index, ground_truth_box in enumerate(ground_truth_boxes):

            iou = calculate_iou(
                predicted_box,
                ground_truth_box
            )

            pairs.append((iou, pred_index, gt_index))

    # Match highest-IoU pairs first, without reusing either box.
    pairs.sort(reverse=True)

    matched_predictions = set()
    matched_ground_truth = set()
    matched_ious = []

    for iou, pred_index, gt_index in pairs:

        if iou < iou_threshold:
            break

        if (
            pred_index not in matched_predictions
            and gt_index not in matched_ground_truth
        ):
            matched_predictions.add(pred_index)
            matched_ground_truth.add(gt_index)
            matched_ious.append(iou)

    true_positives = len(matched_ious)
    false_positives = len(predicted_boxes) - true_positives
    false_negatives = len(ground_truth_boxes) - true_positives

    return {
        "image_name": image_record["image_name"],
        "predicted_boxes": predicted_boxes,
        "ground_truth_boxes": ground_truth_boxes,
        "matched_ious": matched_ious,
        "iou_sum": sum(matched_ious),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    }


def evaluate_dataset(records, detector, iou_threshold=0.5):
    """Evaluate a detector on a complete dataset."""

    results = []

    for record in records:
        result = evaluate_image(
            record,
            detector,
            iou_threshold
        )

        results.append(result)

    return results


def calculate_mean_iou(results):
    """
    Calculate mean IoU over ground-truth boxes.

    Unmatched ground-truth boxes contribute zero.
    """

    total_ground_truth = sum(
        len(result["ground_truth_boxes"])
        for result in results
    )

    total_iou = sum(
        result["iou_sum"]
        for result in results
    )

    if total_ground_truth == 0:
        return 0.0

    return total_iou / total_ground_truth


def calculate_detection_summary(results):
    """Calculate overall detection statistics."""

    true_positives = sum(
        result["true_positives"]
        for result in results
    )

    false_positives = sum(
        result["false_positives"]
        for result in results
    )

    false_negatives = sum(
        result["false_negatives"]
        for result in results
    )

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = (
        true_positives / precision_denominator
        if precision_denominator else 0.0
    )

    recall = (
        true_positives / recall_denominator
        if recall_denominator else 0.0
    )

    return {
        "mean_iou": calculate_mean_iou(results),
        "precision": precision,
        "recall": recall,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    }


def save_results(results, output_path):
    """Save per-image evaluation results as JSON."""
    import numpy as np

    def _json_default(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    output_directory = os.path.dirname(output_path)

    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4, default=_json_default)


def get_worst_cases(results, n=20):
    """Return the n worst-performing images sorted by average IoU ascending."""
    def _avg_iou(res):
        n_gt = max(1, len(res["ground_truth_boxes"]))
        return res["iou_sum"] / n_gt

    return sorted(results, key=_avg_iou)[:n]


def evaluate_noise_robustness(
    records,
    detector,
    noise_type="gaussian",
    levels=(0.02, 0.05, 0.10),
    seeds=(1, 2, 3),
    iou_threshold=0.5
):
    """Evaluate detector across noise levels and seeds, returning mean +/- std IoU."""
    import numpy as np
    from src.data import add_controlled_noise

    summary = {}
    for level in levels:
        ious = []
        for seed in seeds:
            noisy_records = [
                {
                    "image_name": r["image_name"],
                    "image": add_controlled_noise(r["image"], noise_type, level, seed),
                    "boxes": r["boxes"],
                }
                for r in records
            ]
            res = evaluate_dataset(noisy_records, detector, iou_threshold)
            ious.append(calculate_mean_iou(res))
        summary[level] = {
            "mean_iou": float(np.mean(ious)),
            "std_iou": float(np.std(ious)),
            "runs": ious,
        }
    return summary
