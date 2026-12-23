# Windows pilot sample — Linux refitted model diagnostics

These ten figures are generated from the real prediction parquet files of the Linux refit using the original 527,935-row microsecond sampling rule (raw predictions, no clipping). They are not the original Windows prediction files. The historical comparison and differences are documented [here](../../../pilot/README.md). Each figure contains observed vs. predicted, residual scatter, error distribution and time series for the most-sampled validation building.

| Model | Temporal | Cross-building |
|---|---|---|
| Linear Regression | [PNG](lr/temporal_pilot_diagnostics.png) | [PNG](lr/building_pilot_diagnostics.png) |
| Random Forest | [PNG](rf/temporal_pilot_diagnostics.png) | [PNG](rf/building_pilot_diagnostics.png) |
| XGBoost | [PNG](xgb/temporal_pilot_diagnostics.png) | [PNG](xgb/building_pilot_diagnostics.png) |
| LightGBM | [PNG](lgbm/temporal_pilot_diagnostics.png) | [PNG](lgbm/building_pilot_diagnostics.png) |
| CatBoost | [PNG](catboost/temporal_pilot_diagnostics.png) | [PNG](catboost/building_pilot_diagnostics.png) |

[Recomputed metrics](recomputed_metrics.csv) · [Plot script](../../../../plot_pilot_diagnostics.py)

