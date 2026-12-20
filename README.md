# Car License Plate Detection

**CSE281 – Digital Image Processing Project · Alamein International University**
Team (4 members, TA-approved): Youssef George · Kerillos Younan · Nader Elsayed · Bassent Ekramy

## 1. Problem

A traffic-monitoring operator (the user) needs the **location of the license
plate in a car photo** before any reading/OCR step can run. The pipeline
outputs the plate bounding box (or “not found”). A wrong output is costly in
both directions: a missed plate loses the vehicle record entirely (false
negative), while a false box sends a wrong region downstream and wastes the
operator’s review time (false positive). Because both errors matter and the
baselines emit ~11 boxes per image, the project judges methods primarily by
**F1 at IoU ≥ 0.5**, with **IoU** (all-GT denominator: unmatched ground-truth
boxes count 0) as the localisation-quality metric and precision/recall
reported alongside. No machine learning is used — classical image processing
only (enhancement, restoration, frequency-domain filtering, segmentation,
morphology, measurement), as required by the course.

## 2. Dataset

[Car License Plate Detection — Kaggle (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection),
CC0 1.0 Public Domain. 433 real car images, 433 Pascal VOC XML annotations,
471 plate boxes; plates average ≈ 98×35 px (aspect ≈ 2.9). Fixed split
(`dataset_split.json`, seed 42): **303 development** (all tuning) /
**130 test** (used once, after freezing). See `data/README.md` for download
(Kaggle API or the team Drive mirror) — raw data is not stored in git.

## 3. Results

Mean IoU primary definition: all-GT denominator (`src/evaluate.py`).
Matched-only IoU (box tightness when found) is ≈ 0.75 for every method.

Development set (303 images / 330 plates) — used for all tuning:

| Method | IoU (all-GT) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline 1: global threshold 127 | 0.347 | 0.045 | 0.461 | 0.082 |
| Baseline 2: Otsu + 3×3 opening | 0.300 | 0.046 | 0.403 | 0.083 |
| Pipeline A: Sobel magnitude + threshold | 0.262 | 0.021 | 0.346 | 0.040 |
| Pipeline B: + smoothing, Sobel-x, linking closing | 0.362 | 0.057 | 0.488 | 0.102 |
| **Pipeline C (final): + wide closing, hole fill, scored top-1** | **0.287** | **0.417** | **0.382** | **0.399** |

Held-out test set (130 images, single evaluation after freezing):

| Method | IoU (all-GT) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline 1 | 0.428 | 0.053 | 0.553 | 0.096 |
| Baseline 2 | 0.313 | 0.045 | 0.404 | 0.081 |
| Pipeline A | 0.261 | 0.021 | 0.340 | 0.040 |
| Pipeline B | 0.346 | 0.053 | 0.461 | 0.095 |
| **Pipeline C (final)** | **0.222** | **0.323** | **0.298** | **0.310** |

Per-image IoU for the final pipeline on test: mean 0.240, std 0.354,
best 0.966, worst 0.000. Full per-image tables:
`experiments/results/test_evaluation_per_image.csv`; failure categories:
`experiments/results/test_evaluation_failure_analysis.csv`. The dev→test
F1 drop (0.399 → 0.310) is reported honestly in the report — the test
images contain more small/angled plates where the fixed 17×5 closing
structuring element deforms the blob.

> Why not IoU alone? The baselines emit thousands of boxes, so among their
> proposals some box often overlaps the plate (inflating all-GT IoU, e.g.
> Baseline 1 test IoU 0.428). F1 penalises those false positives; on F1 the
> final pipeline beats the best baseline by ≈ 3× on both splits.

## 4. Final pipeline (Pipeline C)

`grayscale → Gaussian smoothing (5×5) → Sobel-x vertical edges → Otsu
threshold → closing (rect 17×5) → opening (3×3) → hole filling → geometry
filter → rank candidates by area × fill-ratio × aspect-Gaussian ×
(0.5 + edge-density) → top-1 box`

Every parameter is in `configs/config.yaml` (section `pipeline_c`) and was
selected on the development set only (`experiments/experiment_log.csv`).
Runtime ≈ 20 ms/image. Key ablations (dev): removing morphology collapses
F1 0.399 → 0.010; Sobel-x ≫ full Sobel (0.057) and LoG (0.038); Otsu on the
edge map ≫ global (0.206) / adaptive (0.076); closing width 17 optimal
(9: 0.266, 25: 0.219, with area ranking); scored ranking beats area-only
(0.399 vs 0.320).

A development-only multi-scale closing experiment (9×3, 17×5, 25×7 with
candidate pooling) did not improve F1 and increased runtime. The original
single-scale Pipeline C remains the final/demo pipeline; results are in
`experiments/results/multiscale_dev_comparison.csv`.

## 5. Repository structure

```text
configs/config.yaml          final configuration (all parameters)
data/                        download.py + README (dataset not in git)
notebooks/01_image_analysis.ipynb   dataset exploration (imports src/)
notebooks/02_results.ipynb          dev/test results + worst cases
src/
  data.py            canonical loading, VOC GT, seeded degradation
  metrics.py         IoU (+ vectorised IoU matrix), MSE, PSNR
  enhancement.py     point ops, histograms, spatial filters (NumPy + OpenCV)
  restoration.py     4 noise models, order-statistic filters
  frequency.py       DFT, ideal/Butterworth/Gaussian filters
  segmentation.py    Roberts/Prewitt/Sobel/LoG, thresholds, NumPy versions
  morphology.py      erosion/dilation/open/close, hole filling, ranking
  pipeline.py        baselines + Pipelines A/B/C (final config)
  evaluate.py        greedy IoU matching, summaries, worst cases, robustness
  run_pipeline.py    single-image entry point + batch evaluation CLI
experiments/         experiment_log.csv, studies, results/, figures/
app/                 Gradio demo (app/app.py)
tests/               pytest: metrics + NumPy-vs-library checks (synthetic data)
report/              report PDF + slides
docs/                milestone 1/2 documents, checklist
dataset_split.json   fixed 303/130 split (seed 42)
```

## 6. Installation

Python ≥ 3.11. Pinned versions are in `requirements.txt`:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 7. Dataset setup

```bash
python data/download.py       # Kaggle API, or use the Drive mirror in data/README.md
# verify layout: data/images/Cars0.png ... data/annotations/Cars432.xml
```

## 8. Run commands

Single raw image (live-demo equivalent; saves annotated output + stages):

```bash
python -m src.run_pipeline --image data/images/Cars0.png --output out.png --stages-dir stages/
```

Batch evaluation on the development set (one method, per-image JSON saved):

```bash
python -m src.run_pipeline --method pipeline_c --split development
python -m src.run_pipeline --method baseline1 --split development
```

Baselines table (`experiments/baseline_results.csv`):

```bash
python experiments/evaluate_baselines.py
```

Experiments (development set only; appends to `experiments/experiment_log.csv`):

```bash
python experiments/bassant_experiments.py
python experiments/additional_studies.py --studies pipelines smoothing enhancement ranking restoration frequency robustness
python experiments/bassant_examples.py   # hand-worked NumPy checks
python experiments/nader_examples.py
python experiments/kiro_examples.py
```

Tests (no dataset needed):

```bash
pytest tests/ -q
```

Demo app:

```bash
pip install -r app/requirements.txt
python app/app.py                # http://127.0.0.1:7860
```

Final test evaluation — **run once** with the frozen configuration
(validate first with `--split development` if you must):

```bash
python experiments/evaluate_test.py --split test
```

## 9. Team and contributions

| Member | Work package | Main files |
|---|---|---|
| Youssef George | Tech Lead: problem formulation, repository/config, integration, final results; NumPy IoU matrix + candidate ranking | `pipeline.py`, `run_pipeline.py`, `metrics.py`, `morphology.py` (ranking), `configs/` |
| Kerillos Younan | Data & Baselines: loading, split/GT, seeded degradation, metrics tests, baseline evaluation; NumPy convolution/erosion (zero-padding) | `data.py`, `metrics.py` (tests), `experiments/evaluate_baselines.py`, notebooks |
| Nader Elsayed | Enhancement + Restoration/Frequency: point ops, NumPy smoothing/sharpening, order-statistic filters, DFT filters, PSNR/D0 studies | `enhancement.py`, `restoration.py`, `frequency.py` |
| Bassent Ekramy | Segmentation, Morphology & Evaluation: edge/threshold studies, NumPy Otsu/Sobel/morphology/hole-filling, failure analysis, demo | `segmentation.py`, `morphology.py`, `evaluate.py`, `app/` |

(Team of four: the Tech Lead also owns data/metrics/baseline integration, per
the specification for teams of five or fewer.)

## 10. Documentation

- `docs/milestone_1.md` — proposal, dataset, metric, roles
- `docs/milestone_2.md` — dataset analysis, split, baseline results
- `report/` — final technical report (PDF) and slides
- AI-assistant use is declared in the report (Sec. 9/10).

**Course:** CSE281 Digital Image Processing · Alamein International University
