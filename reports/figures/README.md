# Visual output gallery

All recorded research figures for the BDG2 study are gathered here. Existing figures are preserved; the six-panel final-run comparison was generated from archived validation metrics without retraining or changing any results.

## Data quality and exploratory analysis

- [Electricity consumption distribution (positive finite sample)](qa/fig_electricity_distribution.png)
- [Building counts by primary use (metadata, all 1,636 buildings)](qa/fig_building_use.png)

## All five model families — reproduced diagnostics

- [15 validation figures grouped by model and protocol](validation_models/README.md)
- [Reproduced metric tables and matching checks](../validation_diagnostics/README.md)
- [Reproduction and diagnostic plotting script](../../phase_extra_all_model_diagnostics.py)

## Original Windows pilot (phase 5; historical, un-clipped predictions)

- [Author's original six-panel image](pilot/all_models_metric_comparison.png) · [Exact replot from original console metrics](pilot/windows_original_metrics_replotted.png)
- [Linux refit using original Windows sample resolution](pilot/windows_us_reproduction.png) · [10 individual model diagnostics](pilot/reproduced_models/README.md)
- [Why the pilot and final metrics differ, numerical comparison, code](../pilot/README.md)

## Final-run comparisons

- [Validation model comparison (Macro-MAE)](validation_model_comparison.svg)
- [Final-run comparison of all six metrics (PNG)](final_model_metrics_comparison.png) · [SVG](final_model_metrics_comparison.svg) · [reproduction script](../../plot_final_validation_metrics.py)
- [Independent test metrics and bootstrap intervals](independent_test_metrics.svg)

## SHAP interpretation audit

- [Actual minimum floor-area SHAP contributions for both selected models](shap_audit/shap_area_contribution_examples.png) · [numeric examples](shap_audit/shap_area_contribution_examples.csv) · [plot code](../../plot_shap_audit_examples.py)
- The −250 tick on the CatBoost beeswarm is an axis label, not a floor-area observation. Within the 384 explanation samples, minimum area attribution is −156.84 kWh for CatBoost and −147.10 kWh for RF. Attributions sum with the SHAP baseline to the raw model prediction; they are not physical energy savings or causal effects.

## Temporal evaluation (Random Forest)

| Visualization | File |
|---|---|
| Observed vs. predicted | [SVG](temporal/test_observed_predicted.svg) |
| Error by building use | [SVG](temporal/test_by_use_category.svg) |
| Error by site | [SVG](temporal/test_by_site_id.svg) |
| Error by season | [SVG](temporal/test_by_season.svg) |
| SHAP global importance | [SVG](temporal/shap_importance.svg) |
| SHAP beeswarm | [PDF](temporal/shap_beeswarm.pdf) |
| Partial dependence | [SVG](temporal/partial_dependence.svg) |

## Building-disjoint evaluation (CatBoost)

| Visualization | File |
|---|---|
| Observed vs. predicted | [SVG](building/test_observed_predicted.svg) |
| Error by building use | [SVG](building/test_by_use_category.svg) |
| Error by site | [SVG](building/test_by_site_id.svg) |
| Error by season | [SVG](building/test_by_season.svg) |
| SHAP global importance | [SVG](building/shap_importance.svg) |
| SHAP beeswarm | [PDF](building/shap_beeswarm.pdf) |
| Partial dependence | [SVG](building/partial_dependence.svg) |

## Area-normalized target (supplementary)

- [Validation comparison](intensity_exploratory/Intensity_Validation_Comparison.png)
- [Retrospective test comparison](intensity_exploratory/Intensity_Test_Comparison.svg)
- [Experiment notes and tables](../intensity_exploratory/README.md)

[All reports and numerical results](../README.md)

