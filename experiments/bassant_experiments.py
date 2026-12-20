"""Segmentation / morphology experiments (Bassent's work package).

Every run changes ONE factor from a fixed reference configuration, is
evaluated on the DEVELOPMENT set only (there is deliberately no option to
run on the test set here) and is appended to the shared experiment log
experiments/experiment_log.csv.

Studies (spec section 3.5):
    threshold      global vs Otsu vs adaptive              (3 values)
    se_size        structuring-element width 9 / 17 / 25   (3 values)
    se_shape       rectangle vs ellipse                    (2 values)
    ablation_*     with/without morphology, Sobel vs LoG vs full Sobel,
                   close->open vs open->close, hole filling on/off,
                   top-1 candidate vs all candidates

Run from the repository root, for example:
    python experiments/bassant_experiments.py
    python experiments/bassant_experiments.py --studies threshold se_size
    python experiments/bassant_experiments.py --max-images 50 --figures 5
"""

import argparse
import csv
import json
import random
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

# Make `src` importable when the script is run from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import get_dataset_records, load_dataset_split  # noqa: E402
from src.enhancement import to_grayscale  # noqa: E402
from src.evaluate import (  # noqa: E402
    calculate_detection_summary,
    evaluate_dataset,
)
from src.morphology import (  # noqa: E402
    extract_connected_components,
    fill_holes,
    filter_plate_candidates,
    morphological_closing,
    morphological_opening,
    select_top_candidates,
)
from src.segmentation import apply_threshold, edge_map  # noqa: E402

AUTHOR = "Bassent"
SEED = 42
IOU_THRESHOLD = 0.5

# --------------------------------------------------------------------------
# Reference configuration (everything else is compared against this one)
# --------------------------------------------------------------------------

REFERENCE = {
    "blur": 5,               # Gaussian smoothing kernel (odd), 0 = none
    "edge": "sobel_x",       # plates have many vertical edges (characters)
    "threshold": "otsu",     # global | otsu | adaptive
    "fixed_value": 127,      # used only by threshold="global"
    "block_size": 31,        # used only by threshold="adaptive"
    "c_value": -5,           # used only by threshold="adaptive"
    "morphology": True,      # False = skip closing / opening / hole filling
    "order": "close_open",   # close_open | open_close
    "se_shape": "rect",      # shape of the closing structuring element
    "se_width": 17,          # width of the closing SE (wide: joins letters)
    "open_size": 3,          # opening SE (removes thin noise)
    "fill_holes": True,
    "top_k": 1,              # keep best k candidates, 0 = keep all
}


def se_height(width):
    """Closing SE height grows with its width (a plate is a wide object)."""

    return max(3, (width // 4) | 1)


def with_changes(**changes):
    """Copy of the reference configuration with some factors changed."""

    config = dict(REFERENCE)
    config.update(changes)

    return config


# Each study = list of (stage, method label, configuration).
STUDIES = {
    "reference": [
        ("reference", "reference", REFERENCE),
    ],
    "threshold": [
        ("threshold", name, with_changes(threshold=name))
        for name in ("global", "otsu", "adaptive")
    ],
    "se_size": [
        ("morphology", f"closing width {width}", with_changes(se_width=width))
        for width in (9, 17, 25)
    ],
    "se_shape": [
        ("morphology", f"closing {shape} SE", with_changes(se_shape=shape))
        for shape in ("rect", "ellipse")
    ],
    "ablation_morphology": [
        ("ablation: morphology", "without morphology",
         with_changes(morphology=False)),
        ("ablation: morphology", "with morphology", REFERENCE),
    ],
    "ablation_edge": [
        ("ablation: edge detector", name, with_changes(edge=name))
        for name in ("sobel_x", "sobel", "log")
    ],
    "ablation_order": [
        ("ablation: operation order", name, with_changes(order=name))
        for name in ("close_open", "open_close")
    ],
    "ablation_fill": [
        ("ablation: hole filling", "without hole filling",
         with_changes(fill_holes=False)),
        ("ablation: hole filling", "with hole filling", REFERENCE),
    ],
    "ablation_ranking": [
        ("ablation: candidate selection", "all candidates",
         with_changes(top_k=0)),
        ("ablation: candidate selection", "top-1 candidate", REFERENCE),
    ],
}

LOG_COLUMNS = [
    "run_id", "date", "author", "pipeline", "stage", "method", "parameters",
    "seed", "images", "time_per_image_ms", "mean_iou", "precision",
    "recall", "f1", "tp", "fp", "fn", "psnr", "mse",
]


# --------------------------------------------------------------------------
# The pipeline under test
# --------------------------------------------------------------------------

def run_stages(image, config):
    """
    Run the segmentation + morphology pipeline and keep every stage.

    Data flow (type, range):
        image (BGR uint8) -> gray uint8 0-255 -> smoothed uint8 0-255
        -> edge map uint8 0-255 -> binary uint8 {0,255}
        -> refined binary uint8 {0,255} -> boxes (x1, y1, x2, y2)
    """

    gray = to_grayscale(image)

    smoothed = gray
    if config["blur"] > 0:
        size = config["blur"]
        smoothed = cv2.GaussianBlur(gray, (size, size), 0)

    edges = edge_map(smoothed, config["edge"])

    binary = apply_threshold(
        edges,
        config["threshold"],
        config["fixed_value"],
        config["block_size"],
        config["c_value"],
    )

    refined = binary

    if config["morphology"]:
        width = config["se_width"]
        closing_size = (width, se_height(width))
        opening_size = config["open_size"]

        def close(mask):
            return morphological_closing(mask, closing_size, config["se_shape"])

        def open_(mask):
            return morphological_opening(mask, opening_size, "rect")

        if config["order"] == "close_open":
            refined = open_(close(binary))
        else:
            refined = close(open_(binary))

        if config["fill_holes"]:
            refined = fill_holes(refined)

    components = extract_connected_components(refined)
    candidates = filter_plate_candidates(
        components, gray.shape, return_components=True
    )

    if config["top_k"] > 0:
        boxes = select_top_candidates(candidates, config["top_k"])
    else:
        boxes = [candidate["box"] for candidate in candidates]

    return {
        "gray": gray,
        "smoothed": smoothed,
        "edges": edges,
        "binary": binary,
        "refined": refined,
        "boxes": boxes,
    }


def make_detector(config):
    """Return detector(image) -> boxes, in the form src.evaluate expects."""

    def detector(image):
        return run_stages(image, config)["boxes"]

    return detector


# --------------------------------------------------------------------------
# Logging and running
# --------------------------------------------------------------------------

def next_run_number(log_path):
    """Continue run numbering from the existing log (shared by the team)."""

    if not log_path.exists():
        return 1

    with open(log_path, newline="") as file:
        return sum(1 for _ in csv.DictReader(file)) + 1


def append_to_log(log_path, rows):
    """Append rows to the CSV log, writing the header if the file is new."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log_path.exists()

    with open(log_path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS)

        if is_new:
            writer.writeheader()

        writer.writerows(rows)


def run_one(records, stage, method, config, run_id):
    """Evaluate one configuration on the development records."""

    detector = make_detector(config)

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
        "run_id": run_id,
        "date": date.today().isoformat(),
        "author": AUTHOR,
        "pipeline": "segmentation+morphology (reference-based)",
        "stage": stage,
        "method": method,
        "parameters": json.dumps(config, sort_keys=True),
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


def load_development_records(args):
    """Load the DEVELOPMENT split only (test set is never touched here)."""

    development_images, _ = load_dataset_split(args.split_path)

    if args.max_images and args.max_images < len(development_images):
        chooser = random.Random(SEED)
        development_images = chooser.sample(development_images, args.max_images)

    return get_dataset_records(
        development_images, args.images_dir, args.annotations_dir
    )


def save_stage_figures(records, config, output_dir, count):
    """Save a stage-by-stage panel for the first `count` images."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    for record in records[:count]:
        stages = run_stages(record["image"], config)

        # OpenCV images are BGR; convert to RGB before displaying.
        rgb = cv2.cvtColor(record["image"], cv2.COLOR_BGR2RGB)

        panels = [
            ("Input + boxes", rgb),
            ("Gray, smoothed", stages["smoothed"]),
            (f"Edge map ({config['edge']})", stages["edges"]),
            (f"Binary ({config['threshold']})", stages["binary"]),
            ("After morphology", stages["refined"]),
        ]

        figure, axes = plt.subplots(1, len(panels), figsize=(18, 3.5))

        for axis, (title, panel) in zip(axes, panels):
            axis.imshow(panel, cmap=None if panel.ndim == 3 else "gray")
            axis.set_title(title, fontsize=9)
            axis.axis("off")

        for x1, y1, x2, y2 in record["boxes"]:
            axes[0].add_patch(plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", lw=2))

        for x1, y1, x2, y2 in stages["boxes"]:
            axes[0].add_patch(plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=2))

        figure.suptitle(
            f"{record['image_name']}  (green = ground truth, red = prediction)",
            fontsize=10)
        figure.tight_layout()

        name = Path(record["image_name"]).stem
        figure.savefig(output_dir / f"stages_{name}.png", dpi=110)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Segmentation/morphology experiments (development set)"
    )
    parser.add_argument("--studies", nargs="+", default=list(STUDIES),
                        choices=list(STUDIES))
    parser.add_argument("--images-dir", default=str(Path("data") / "images"))
    parser.add_argument("--annotations-dir",
                        default=str(Path("data") / "annotations"))
    parser.add_argument("--split-path", default="dataset_split.json")
    parser.add_argument("--log", default=str(
        REPO_ROOT / "experiments" / "experiment_log.csv"))
    parser.add_argument("--max-images", type=int, default=0,
                        help="random subset of the development set (seed 42)")
    parser.add_argument("--figures", type=int, default=0,
                        help="save stage figures for N images (reference run)")
    args = parser.parse_args()

    print("Loading development images...")
    records = load_development_records(args)
    print(f"Development images: {len(records)}")

    log_path = Path(args.log)
    run_number = next_run_number(log_path)
    rows = []

    for study_name in args.studies:
        for stage, method, config in STUDIES[study_name]:
            run_id = f"B-{run_number:03d}"
            row = run_one(records, stage, method, config, run_id)
            rows.append(row)
            run_number += 1

            print(f"{run_id} | {stage:<30} | {method:<22} | "
                  f"IoU {row['mean_iou']:.3f} | P {row['precision']:.3f} | "
                  f"R {row['recall']:.3f} | F1 {row['f1']:.3f} | "
                  f"{row['time_per_image_ms']:.1f} ms/img")

    append_to_log(log_path, rows)
    print(f"\nAppended {len(rows)} runs to {log_path}")

    if args.figures:
        figure_dir = REPO_ROOT / "experiments" / "figures"
        save_stage_figures(records, REFERENCE, figure_dir, args.figures)
        print(f"Stage figures saved in {figure_dir}")


if __name__ == "__main__":
    main()
