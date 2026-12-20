
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import (
    load_image,
    load_dataset_split,
    get_dataset_records
)

from src.pipeline import get_detector

from src.evaluate import (
    evaluate_dataset,
    calculate_detection_summary,
    save_results
)


def run_experiment(
    method_name,
    split_name,
    images_dir,
    annotations_dir,
    split_path
):
    """Run and evaluate one detection method."""

    development_images, test_images = load_dataset_split(
        split_path
    )

    if split_name == "development":
        selected_images = development_images
    elif split_name == "test":
        selected_images = test_images
    else:
        raise ValueError("Split must be development or test.")

    print("Loading dataset...")

    records = get_dataset_records(
        selected_images,
        images_dir,
        annotations_dir
    )

    print("Images loaded:", len(records))

    detector = get_detector(method_name)

    print("Running method:", method_name)

    results = evaluate_dataset(
        records,
        detector,
        iou_threshold=0.5
    )

    summary = calculate_detection_summary(results)

    output_path = os.path.join(
        "experiments",
        f"{method_name}_{split_name}_results.json"
    )

    save_results(results, output_path)

    print("\nEVALUATION RESULTS")
    print("------------------")
    print("Method:", method_name)
    print("Dataset split:", split_name)
    print("Mean IoU:", summary["mean_iou"])
    print("Precision:", summary["precision"])
    print("Recall:", summary["recall"])
    print("True positives:", summary["true_positives"])
    print("False positives:", summary["false_positives"])
    print("False negatives:", summary["false_negatives"])
    print("Results saved to:", output_path)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Car License Plate Detection Project"
    )

    parser.add_argument(
        "--method",
        default="baseline1",
        choices=[
            "baseline1",
            "baseline2",
            "pipeline_a",
            "pipeline_b",
            "pipeline_c"
        ]
    )

    parser.add_argument(
        "--split",
        default="development",
        choices=["development", "test"]
    )

    parser.add_argument(
        "--images-dir",
        default=os.path.join("data", "images")
    )

    parser.add_argument(
        "--annotations-dir",
        default=os.path.join("data", "annotations")
    )

    parser.add_argument(
        "--split-path",
        default="dataset_split.json"
    )

    parser.add_argument(
        "--image",
        default=None,
        help="Optional path to a single raw image for inference."
    )

    args = parser.parse_args()

    if args.image:
        image = load_image(args.image)
        detector = get_detector(args.method)
        t0 = time.perf_counter()
        boxes = detector(image)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Method: {args.method} | Time: {elapsed_ms:.2f} ms | Boxes: {boxes}")
        return

    run_experiment(
        method_name=args.method,
        split_name=args.split,
        images_dir=args.images_dir,
        annotations_dir=args.annotations_dir,
        split_path=args.split_path
    )


if __name__ == "__main__":
    main()
