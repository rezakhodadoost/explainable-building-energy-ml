# Visual output gallery

All recorded research figures for the BDG2 study are gathered here. Existing figure bytes were preserved; no metrics or images were recomputed.

## Data quality and exploratory analysis

- [Electricity consumption distribution (positive finite sample)](qa/fig_electricity_distribution.png)
- [Building counts by primary use (metadata, all 1,636 buildings)](qa/fig_building_use.png)

## Main comparisons

- [Validation model comparison](validation_model_comparison.svg)
- [Independent test metrics and bootstrap intervals](independent_test_metrics.svg)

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
