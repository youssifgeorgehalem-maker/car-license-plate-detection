"""
Runnable pipeline entry point (spec 3.7).

Single image (demo / live run):
    python -m src.run_pipeline --image data/images/Cars0.png --output out.png

Batch evaluation:
    python -m src.run_pipeline --method pipeline_c --split development
    python -m src.run_pipeline --method pipeline_c --split test

detect_single_image() is the function the demo app (app/) calls: it
takes a raw image file, applies the full pipeline and returns the
annotated output image together with the final measurement (boxes).
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2  # noqa: E402

from src.data import get_dataset_records, load_dataset_split, load_image  # noqa: E402
from src.evaluate import (  # noqa: E402
    calculate_detection_summary,
    evaluate_dataset,
    save_results,
)
from src.pipeline import get_detector, pipeline_c_stages  # noqa: E402

METHODS = [
    "baseline1",
    "baseline2",
    "pipeline_a",
    "pipeline_b",
    "pipeline_c",
    "final",
]


def detect_single_image(image_path, method="pipeline_c"):
    """
    Run the full pipeline on one raw image file.

    Returns a dict with:
      boxes          predicted boxes [(x1, y1, x2, y2), ...]
      annotated      BGR uint8 copy of the input with boxes drawn (red)
      stages         intermediate stage images (Pipeline C only, else None)
      candidates     ranked candidate components (Pipeline C only)
      time_ms        total processing time in milliseconds
      method         method name used
      image_path     input path as given
    """

    image = load_image(image_path)

    start = time.perf_counter()
    stages = None
    candidates = None
    if method == "pipeline_c":
        result = pipeline_c_stages(image)
        boxes = result["boxes"]
        stages = {
            key: result[key]
            for key in ("gray", "smoothed", "edges", "binary", "refined")
        }
        candidates = result["candidates"]
    else:
        boxes = get_detector(method)(image)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    annotated = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)

    plain_boxes = [tuple(int(v) for v in box) for box in boxes]

    return {
        "boxes": plain_boxes,
        "annotated": annotated,
        "stages": stages,
        "candidates": candidates,
        "time_ms": elapsed_ms,
        "method": method,
        "image_path": str(image_path),
    }


def save_stage_images(result, output_dir):
    """Write every intermediate stage of a Pipeline C run as PNG files."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "annotated.png"), result["annotated"])
    if result["stages"]:
        for name, stage_image in result["stages"].items():
            cv2.imwrite(str(output_dir / f"stage_{name}.png"), stage_image)
    return output_dir


def run_experiment(method_name, split_name, images_dir, annotations_dir, split_path):
    """Run and evaluate one detection method on a whole split."""

    development_images, test_images = load_dataset_split(split_path)

    if split_name == "development":
        selected_images = development_images
    elif split_name == "test":
        selected_images = test_images
    else:
        raise ValueError("Split must be development or test.")

    print("Loading dataset...")
    records = get_dataset_records(selected_images, images_dir, annotations_dir)
    print("Images loaded:", len(records))

    detector = get_detector(method_name)
    print("Running method:", method_name)

    start = time.perf_counter()
    results = evaluate_dataset(records, detector, iou_threshold=0.5)
    elapsed = time.perf_counter() - start

    summary = calculate_detection_summary(results)
    precision, recall = summary["precision"], summary["recall"]
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    output_path = os.path.join(
        "experiments", f"{method_name}_{split_name}_results.json")
    save_results(results, output_path)

    print("\nEVALUATION RESULTS")
    print("------------------")
    print("Method:", method_name)
    print("Dataset split:", split_name)
    print("Mean IoU (all-GT denominator):", round(summary["mean_iou"], 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("True positives:", summary["true_positives"])
    print("False positives:", summary["false_positives"])
    print("False negatives:", summary["false_negatives"])
    print(f"Time: {elapsed:.2f}s ({1000 * elapsed / len(records):.1f} ms/image)")
    print("Results saved to:", output_path)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Car License Plate Detection - final pipeline")
    parser.add_argument("--method", default="pipeline_c", choices=METHODS)
    parser.add_argument("--split", default="development",
                        choices=["development", "test"])
    parser.add_argument("--images-dir", default=os.path.join("data", "images"))
    parser.add_argument("--annotations-dir",
                        default=os.path.join("data", "annotations"))
    parser.add_argument("--split-path", default="dataset_split.json")
    parser.add_argument("--image", default=None,
                        help="Path to a single raw image (demo mode).")
    parser.add_argument("--output", default=None,
                        help="Where to save the annotated image (demo mode).")
    parser.add_argument("--stages-dir", default=None,
                        help="Directory for intermediate stage PNGs "
                             "(demo mode, Pipeline C only).")

    args = parser.parse_args()

    if args.image:
        result = detect_single_image(args.image, method=args.method)
        print(f"Method: {args.method}")
        print(f"Time: {result['time_ms']:.1f} ms")
        print(f"Boxes: {result['boxes']}")
        if args.output:
            cv2.imwrite(args.output, result["annotated"])
            print(f"Annotated image saved to: {args.output}")
        if args.stages_dir:
            save_stage_images(result, args.stages_dir)
            print(f"Stage images saved to: {args.stages_dir}")
        return

    run_experiment(
        method_name=args.method,
        split_name=args.split,
        images_dir=args.images_dir,
        annotations_dir=args.annotations_dir,
        split_path=args.split_path,
    )


if __name__ == "__main__":
    main()
