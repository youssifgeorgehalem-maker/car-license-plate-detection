"""
Gradio demo for the CSE281 Car License Plate Detection project.

Upload a car photo and the selected pipeline draws the detected plate
box(es). For the final Pipeline C the intermediate stages (smoothed,
edges, binary, refined) are shown as well - useful for the live demo,
including on failure cases.

Run locally from the repository root:
    pip install -r requirements.txt -r app/requirements.txt
    python app/app.py
then open http://127.0.0.1:7860

A command-line equivalent (no Gradio needed):
    python -m src.run_pipeline --image <image.png> --output out.png
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import get_detector, pipeline_c_stages  # noqa: E402

METHODS = ["pipeline_c", "pipeline_b", "pipeline_a", "baseline2", "baseline1"]
LABELS = {
    "pipeline_c": "Pipeline C (final)",
    "pipeline_b": "Pipeline B",
    "pipeline_a": "Pipeline A",
    "baseline2": "Baseline 2 (Otsu + opening)",
    "baseline1": "Baseline 1 (global threshold)",
}


def draw_boxes(rgb_image, boxes):
    """Draw boxes on an RGB copy (convert to BGR for OpenCV drawing)."""
    if rgb_image.ndim == 2:
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_GRAY2RGB)
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    for box in boxes:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def process_image(rgb_image, method):
    """
    Run a detector on an RGB numpy image (as Gradio provides).

    Returns (annotated_rgb, stage_gallery_items, info_text).
    """

    if rgb_image is None:
        return None, [], "Please upload an image first."

    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    start = time.perf_counter()
    gallery = []
    candidates_text = ""
    if method == "pipeline_c":
        result = pipeline_c_stages(bgr)
        boxes = result["boxes"]
        gallery = [
            (result["smoothed"], "Gaussian smoothing"),
            (result["edges"], "Sobel-x edge map"),
            (result["binary"], "Otsu binary"),
            (result["refined"], "Morphology (close/open/fill)"),
        ]
        ranked = result["candidates"][:3]
        if ranked:
            candidates_text = "\nTop candidates (score): " + "; ".join(
                f"{tuple(int(v) for v in c['box'])} score={c.get('score', 0):.0f}"
                for c in ranked
            )
    else:
        boxes = get_detector(method)(bgr)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    annotated = draw_boxes(rgb_image, boxes)

    if boxes:
        info = (
            f"{LABELS.get(method, method)}: {len(boxes)} plate box(es) "
            f"in {elapsed_ms:.0f} ms\n"
            + "\n".join(
                f"  box {i + 1}: {tuple(int(v) for v in box)}"
                for i, box in enumerate(boxes)
            )
            + candidates_text
        )
    else:
        info = (
            f"{LABELS.get(method, method)}: no plate found "
            f"in {elapsed_ms:.0f} ms (failure case - see stages)."
        )

    return annotated, gallery, info


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Car License Plate Detection - CSE281") as demo:
        gr.Markdown(
            "# Car License Plate Detection (classical image processing)\n"
            "Upload a car photo. **Pipeline C (final)** smooths, extracts "
            "vertical (Sobel-x) edges, thresholds, groups them with a wide "
            "17x5 closing, fills holes and ranks candidates by "
            "area x fill x aspect x edge-density."
        )
        with gr.Row():
            input_image = gr.Image(label="Input image", type="numpy")
            annotated_image = gr.Image(label="Annotated output")
        method_dropdown = gr.Dropdown(
            choices=[(LABELS[m], m) for m in METHODS],
            value="pipeline_c",
            label="Method",
        )
        run_button = gr.Button("Detect plate", variant="primary")
        info_text = gr.Textbox(label="Result", lines=5)
        gallery = gr.Gallery(
            label="Pipeline C stages", columns=4, height=220)
        run_button.click(
            fn=process_image,
            inputs=[input_image, method_dropdown],
            outputs=[annotated_image, gallery, info_text],
        )
        gr.Markdown(
            "No machine learning is used. Boxes are evaluated with IoU "
            "(see the report). Try an unseen image - and a hard one: "
            "heavy salt-and-pepper noise or a tiny/angled plate are known "
            "failure modes.")
    return demo


if __name__ == "__main__":
    build_demo().launch()


# Keep a module-level handle for import-based testing without launching.
demo = None
