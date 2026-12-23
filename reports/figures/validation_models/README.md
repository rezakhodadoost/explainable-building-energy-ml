# Validation diagnostics by model

Five model families × three validation protocols. Each image contains four diagnostic panels. All results are reproduced from source code and verified data; no held-out test is re-evaluated.

| Model | Temporal | Cross-building | Cross-site |
|---|---|---|---|
| Linear Regression | [PNG](lr/temporal_validation_diagnostics.png) | [PNG](lr/building_validation_diagnostics.png) | [PNG](lr/site_validation_diagnostics.png) |
| Random Forest | [PNG](rf/temporal_validation_diagnostics.png) | [PNG](rf/building_validation_diagnostics.png) | [PNG](rf/site_validation_diagnostics.png) |
| XGBoost | [PNG](xgb/temporal_validation_diagnostics.png) | [PNG](xgb/building_validation_diagnostics.png) | [PNG](xgb/site_validation_diagnostics.png) |
| LightGBM | [PNG](lgbm/temporal_validation_diagnostics.png) | [PNG](lgbm/building_validation_diagnostics.png) | [PNG](lgbm/site_validation_diagnostics.png) |
| CatBoost | [PNG](catboost/temporal_validation_diagnostics.png) | [PNG](catboost/building_validation_diagnostics.png) | [PNG](catboost/site_validation_diagnostics.png) |

[All numerical outputs and reproducibility details](../../validation_diagnostics/README.md)

[Reproduction code](../../../phase_extra_all_model_diagnostics.py)
