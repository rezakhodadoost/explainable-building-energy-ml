# Explainable Building Energy ML

Research on hourly building electricity prediction, cross-building generalization, and explainable machine learning.

## Phase 1: Data acquisition and exploratory QA

Primary objective: hourly electricity consumption in kWh. Source: https://github.com/buds-lab/building-data-genome-project-2 and Miller et al. (2020), https://doi.org/10.1038/s41597-020-00712-x.

## Status
The official Git LFS manifest was retrieved on 2026-12-22. Actual CSV downloads could not be completed in the authoring environment (connection/certificate error). No real-data QA statistics or model results are claimed. The package is intended for Windows or Google Colab with access to GitHub media. The manifest binds the exact expected bytes, not merely file names.

## Windows
Extract the ZIP and open PowerShell in this directory.
```powershell
python -m pip install -r requirements.txt
python phase1.py
```
Add `--all-meters` to download and audit raw hot water, chilled water, steam and gas separately. Alternatively place official verified CSVs under the bdg2/ folder (preserve the data/ tree) and run `python phase1.py --audit-only`.

## Colab
Open Phase1_BDG2.ipynb. Run cells in order. The notebook is self-contained and downloads the core CSVs; it does not fit models. Outputs are written to results/.

## Outputs
- qa_summary.json, metadata_fields.csv, weather_fields.csv
- building_use_counts.csv and high-resolution usage plot
- electricity_building_qa.csv (counts, extrema, percentiles)
- electricity distribution plot (reproducible random sample, excludes zeros only from the log plot)
- annual electricity intensity for complete nonnegative years (not total building EUI)
- separate QA per additional requested meter

## Interpretation and next steps
Raw values are not edited. Zero and negative readings are flagged, not automatically removed; investigate sustained zero periods, meter-specific behavior and provider cleaning rules. Audit entity keys and weather timestamp alignment before joining. Weather uses local timestamps with DST ignored according to the dataset documentation. Relative humidity may be derived from air/dew-point temperature after validation. No imputation or target-derived features in this phase. ASHRAE GEPIII overlaps BDG2, so it is not independent validation data. Before modeling: lock building-disjoint and chronological splits, train-only preprocessing, exclude contemporaneous consumption-derived EUI from predictors, define MAPE on positive targets and report eligible coverage. Use held-out buildings and potentially held-out sites to assess transfer. SHAP and PDP describe model associations, not causal effects.

## Research roadmap

1. Acquire and audit BDG2 data.
2. Implement leakage-safe preprocessing and feature engineering.
3. Benchmark Linear Regression, Random Forest, XGBoost, LightGBM, and CatBoost.
4. Evaluate temporal and building-disjoint generalization using MAE, RMSE, R², and positive-target MAPE.
5. Compare SHAP and PDP explanations across building uses and validation regimes.
6. Prepare reproducible figures, tables, and evidence for the manuscript.

Model scores and findings remain pending until evaluation on verified real data.

## Offline tests

Run `python -m unittest discover -s tests -v`. These tests exercise integrity checks and QA with synthetic fixtures, not real-world research observations.
