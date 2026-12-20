
# Milestone 1 & 2 – Submission Checklist

## Milestone 1
- [x] Project topic selected
- [x] Dataset selected
- [x] Dataset license checked
- [x] IoU selected as primary metric
- [x] GitHub repository created
- [x] Team roles confirmed
- [x] Four-member team approved by TA

## Milestone 2
- [x] Dataset analysis completed
- [x] Sample images inspected
- [x] Annotation visualization completed
- [x] Dataset statistics calculated
- [x] Annotation validation completed
- [x] Development/test split created
- [x] IoU, MSE and PSNR implemented and tested
- [x] Both baselines evaluated on development set
- [x] Colab notebook saved with outputs
- [x] Evidence of at least two specified image difficulties documented

## Files to Include
- [x] `docs/milestone_1.md`
- [x] `docs/milestone_2.md`
- [x] `notebooks/01_image_analysis.ipynb`
- [x] `dataset_split.json`


## Important Notes
- The 130 test images were kept untouched for all tuning and evaluated
  exactly once, after the final configuration was frozen
  (`experiments/results/test_evaluation_summary.csv`).
- Advanced pipelines A, B and C are implemented, tuned on the
  development set, and recorded in `experiments/experiment_log.csv`.
- Primary Mean IoU definition: all-GT denominator (unmatched GT boxes
  count 0), computed by `src/evaluate.py`. Matched-only mean IoU is
  reported secondarily and always labelled as such.
