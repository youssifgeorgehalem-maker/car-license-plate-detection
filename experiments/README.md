# Experiments

Everything here was run on the **development set** (303 images) unless a
file explicitly says "test" (the single frozen test evaluation).

| File | Contents | Owner |
|---|---|---|
| `experiment_log.csv` | One row per detection run: run_id, date, author, pipeline, stage, method, parameters, seed, images, ms/image, IoU/P/R/F1, TP/FP/FN (Bassent B-…, additional studies X-…) | all |
| `bassant_experiments.py` | Threshold/SE-size/SE-shape studies + 5 ablations (dev-only by design) | Bassent |
| `additional_studies.py` | Pipelines comparison, smoothing, enhancement, ranking, restoration PSNR, frequency D0, noise robustness | Kerillos / Youssef / Nader |
| `compare_pipelines.py` | Baselines + Pipelines A/B/C on dev, appends to the log | Kerillos |
| `evaluate_baselines.py` | Regenerates `baseline_results.csv` via `src/evaluate.py` | Kerillos |
| `evaluate_test.py` | **Single** frozen test-set evaluation + failure categorisation (validate with `--split development` first) | Bassent/Youssef |
| `multiscale_pipeline.py` | Development-only comparison of fixed Pipeline C with 9×3/17×5/25×7 candidate pooling; deterministic 61-image validation subset | Youssef |
| `bassant_examples.py`, `nader_examples.py`, `kiro_examples.py` | Hand-worked 3×3/5×5 examples + NumPy-vs-library checks | Bassent / Nader / Kerillos |
| `results/` | `restoration_study.csv`, `frequency_study.csv`, `robustness_study.csv`, `test_evaluation_*.csv` | — |
| `figures/` | Stage panels, analysis figures, test-failure figures | — |

Reproduce the detection studies:

```bash
python experiments/bassant_experiments.py
python experiments/additional_studies.py --studies pipelines smoothing enhancement ranking restoration frequency robustness
python experiments/evaluate_baselines.py
```

(Note: re-running appends new rows to `experiment_log.csv` with fresh
run numbers/dates; committed numbers in the report came from the runs
recorded there.)

The multi-scale study writes `multiscale_dev_comparison.csv` and
`multiscale_dev_per_image.csv`. It loads only development records; the
multi-scale candidate-pooling variant did not improve over the frozen
Pipeline C and is not used by the demo.
