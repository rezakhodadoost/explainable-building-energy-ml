# Original pilot vs. final experiment — provenance audit

The original six-panel image supplied by the author is retained unchanged at
[all_models_metric_comparison.png](../figures/pilot/all_models_metric_comparison.png).
It was produced by phase 5 on Windows, **not** by the final-run model selection.

- [Original Windows console metrics](windows_original_validation.csv): all ten model/protocol rows transcribed from the author's original terminal outputs. Macro-MAE was printed to six decimal places; other metrics retain the console precision. This is historical evidence, not a new fit.
- [Replotted original chart](../figures/pilot/windows_original_metrics_replotted.png) ([SVG](../figures/pilot/windows_original_metrics_replotted.svg)) uses exactly those historical numbers and the six original metrics. The script is [plot_original_pilot_metrics.py](../../plot_original_pilot_metrics.py).
- [Original Windows sample re-run](windows_us_reproduction.csv): all five families refitted on the reproduced microsecond-hash sample using the original phase-5 scripts and un-clipped predictions.
- [Re-run figure](../figures/pilot/windows_us_reproduction.png) and [individual model diagnostics](../figures/pilot/reproduced_models/README.md): actual re-run predictions, not fabricated historical points.
- [Nanosecond pilot re-run](linux_ns_reproduction.csv): unchanged phase-5 models on the other timestamp resolution; included only to identify the cause of the discrepancy.
- [Final-run comparison](../figures/final_model_metrics_comparison.png) and [validation table](../validation_summary.csv) are the correct sources for describing the **final** experiment. Its 15 model diagnostics are [here](../figures/validation_models/README.md).
- [Final test audit (47 checks)](../test_reproduction_audit.csv): frozen test metrics, subgroup metrics, bootstrap intervals, stored SHAP additivity/importance/raw predictions, recomputed PDP and intensity experiment metrics all reproduced.

See [every metric side by side](version_comparison.csv) for the historical Windows run, us and ns re-runs, and the final-run best configuration.

## Why the values differ

Pandas hashes the underlying datetime integer representation: microseconds and nanoseconds produce different hash buckets for the same building/hour. The original Windows console reported 527,935 sampled rows. Explicitly hashing microseconds reproduces every original split count, while the nanosecond hash reproduces the final run's 527,799 development-sample rows. The final experiment also clips negative predictions to zero and evaluates additional predefined configurations, unlike phase 5.

| Split | Windows / explicit us | Final / explicit ns |
|---|---:|---:|
| Total 2% sample | 527,935 | 527,799 |
| Temporal training | 219,123 | 218,730 |
| Temporal validation | 43,386 | 43,723 |
| Temporal test (2% pilot only) | 265,426 | 265,346 |
| Building training | 369,174 | 368,850 |
| Building validation | 79,351 | 79,416 |
| Building test (2% pilot only) | 79,410 | 79,533 |

The exact final sample parquet SHA-256 remains
`6d2584d0d4e5518370b04cc65bfbca9b86432a1bba7cf5e560fbc66690d1a990`
after explicitly pinning the final sampler to nanoseconds. The source data were
re-verified, and the final reported numbers were not replaced by pilot numbers.

The historical Windows sample's full parquet and model package versions are not archived. Explicit us matches every split count and the original LR metrics to floating-point precision; LightGBM and CatBoost also match their original console metrics to floating-point/printed precision. Random Forest has small remaining differences; XGBoost has a larger discrepancy in building-disjoint R² (original 0.229480, refit 0.011202). These are not an exact reproduction of the original model fits; the original Windows library versions and fitted model/prediction files are needed to definitively isolate the remaining discrepancy. Do not silently substitute the new refit's values for the historical logs.

## Reproduce

From the repository root with the verified BDG2 files and pinned dependencies:

```powershell
python phase2_integrate.py
python phase3_features.py
python phase4_split.py
python phase5_pilot.py --timestamp-hash-unit us
python phase5_linear.py
python phase5_tree_models.py --model rf
python phase5_tree_models.py --model xgb
python phase5_tree_models.py --model lgbm
python phase5_tree_models.py --model catboost
python phase5_compare_models.py
python plot_pilot_diagnostics.py
python plot_original_pilot_metrics.py
```

The phase 2/3 scripts require fresh output directories. Run the above in a separate working copy if existing research outputs must be preserved. Phase 5 has an explicit `--timestamp-hash-unit ns` option for the alternative sampling comparison. No test-set metrics are used to choose the pilot or final model.
