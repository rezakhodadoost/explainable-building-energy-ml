# Explainable Building Energy ML

**Hourly electricity prediction under temporal, cross-building and exploratory cross-site transfer conditions.**

A reproducible study of the Building Data Genome Project 2 (BDG2) with validation-only model selection, independent test evaluation, model explanations and building-level uncertainty intervals.

## Which comparison should I use?

**Do not mix the original phase-5 Windows pilot with the final run.** The original chart and its console metrics are [preserved here](reports/pilot/README.md); the [original six-panel image](reports/figures/pilot/all_models_metric_comparison.png) and exact [replot](reports/figures/pilot/windows_original_metrics_replotted.png) describe the pilot. The [final validation comparison](reports/figures/final_model_metrics_comparison.png) describes the final-run selection. The audit identified the timestamp hash unit (microseconds vs nanoseconds), output clipping and different configurations as the sources of non-comparability. The code now fixes the sampling resolution explicitly. [Full audit](reports/pilot/README.md) · [47 reproduced final test checks](reports/test_reproduction_audit.csv).

## Results (real BDG2 data)

| Independent protocol | Validation-selected model | Test readings | Macro-MAE (kWh) | MAE (kWh) | RMSE (kWh) | R² |
|---|---|---:|---:|---:|---:|---:|
| Temporal | Random Forest | 1,325,762 | 41.21 | 40.89 | 219.29 | 0.520 |
| Building-disjoint | CatBoost | 394,954 | 91.63 | 91.39 | 209.01 | 0.339 |
| Site-disjoint (exploratory) | Linear regression | 75,857 | 130.53 | 130.17 | 313.11 | 0.318 |

The primary two models were selected using the validation building-macro MAE, then refitted on development data and evaluated on untouched test partitions. The test baseline is important: on held-out buildings, linear regression attained Macro-MAE 91.11 kWh and R² 0.417, so CatBoost's superiority does **not** generalize to this test. The two primary test samples are approximately 10% of eligible held-out hourly readings; the supplementary site protocol uses 2%. They are not exhaustive full-population tests and the protocols may overlap in observations.

![Validation model comparison](reports/figures/validation_model_comparison.svg)

![Independent test results with building-bootstrap intervals](reports/figures/independent_test_metrics.svg)

Read the [research findings and reproducibility notes](reports/RESEARCH_FINDINGS.md), [Persian summary](reports/SUMMARY_FA.md), [complete test metrics](reports/test_summary.csv), [paired bootstrap contrasts](reports/paired_comparison_intervals.csv), and [literature context](reports/LITERATURE.md).

## Data

Primary source: [Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2), [dataset paper](https://doi.org/10.1038/s41597-020-00712-x), [release](https://doi.org/10.5281/zenodo.3887306). Three source files were verified against the SHA-256 manifest. The raw electricity grid contains 27,684,432 potential readings and 26,372,337 finite nonnegative observations in 1,578 electricity-meter building columns; 1,312,095 cells are missing. The broader metadata includes 1,636 buildings at 19 sites. No raw dataset, fitted model weights or row-level test predictions are tracked in Git.

The final experiment predicts **hourly electricity (kWh)** conditional on calendar, metadata and contemporaneous weather. It is not a forecast using unknown future weather, a total heating/cooling demand prediction, an efficiency classification, or proof of energy savings.

## Reproduce the final experiment

Python 3.12 recommended. On Windows PowerShell, from the project root:

```powershell
python -m pip install -r requirements.txt
python phase1.py
python phase6_prepare.py
python phase6_zero_boundary_audit.py
python phase6_final_evaluation.py
python phase7_explain.py
python phase8_report.py
python phase9_site_holdout.py
python -m unittest discover -s tests -v
```

If the verified files already exist in `bdg2/data/...`, run `python phase1.py --audit-only` instead of downloading again. Earlier audit scripts (`phase2_quality.py`, `phase2_sensitivity.py`, `phase2_weather.py`, `phase2_outliers.py`, `phase2_integration_check.py`) reproduce the additional QA tables. The direct sampler avoids the large intermediate tables used in the original pilot phases. The sampling rule follows the original 2% design; the original Windows sample used a microsecond timestamp hash; the final sample uses explicit nanoseconds. Both are now reproducible by the respective sampler options; exact model refits can still vary across library versions/platforms. The committed [environment](reports/run_environment.json) and [sampling manifest](reports/sample_manifest.json) specify this run. Use the same package versions for comparison; timings and serialized parquet hashes can vary across platforms.

Run the final scripts from the repository root. They write generated files to ignored `results/final/`. The `reports/` directory is the preserved evidence snapshot from this actual run, including PNG/PDF-generation code and vector figures.

## Experimental design

- Chronological: train Jan–Oct 2016, validate Nov–Dec 2016, test calendar year 2017.
- Building-disjoint: seeded 70/15/15 building-ID partition; a building never crosses partitions within this protocol.
- Site-disjoint: exploratory 13/3/3 site partition, with distinct buildings and sites.
- Development: deterministic 2% hourly sampling; median imputation fitted on training only and unknown categories ignored. No target, building ID, site ID, contemporaneous EUI or historical consumption feature enters the predictor.
- Validation: 9 predefined configurations over 5 model families (Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost).
- Test: frozen model choice, train+validation refit, nonnegative clipping for all models, common test rows for selected model, linear comparator, and exclusion of prolonged-zero training readings.
- Interpretability: SHAP on 384 held-out cases per primary model; partial dependence on 1,200 held-out covariate rows and train-defined quantile grids. Model associations are not causal.
- Uncertainty: 1,000 building-cluster bootstrap replicates, with paired model contrasts on identical test rows; no claim of independent-site uncertainty coverage.

## Key outputs

| Evidence | Path |
|---|---|
| Source QA & data sensitivity | [reports/qa](reports/qa/) |
| Model selection, test metrics and all subgroup diagnostics | [temporal](reports/temporal/) · [building](reports/building/) · [site](reports/site/) |
| SHAP global and subgroup values, example contributions, PDP data | [temporal explainability](reports/temporal/) · [building explainability](reports/building/) |
| All manuscript figures in one place | [Figure gallery](reports/figures/README.md) |
| All five model families, reproduced validation diagnostics | [15 figures](reports/figures/validation_models/README.md) · [metrics and verification](reports/validation_diagnostics/README.md) |
| Full validation/test tables and bootstrap CI | [Research outputs index](reports/README.md) |
| Supplementary area-normalized target | [Exploratory results](reports/intensity_exploratory/README.md) |

The earlier phase 1–5 scripts and notebook remain available for reproducing the original exploratory/pilot workflow. Results from the final run must not be conflated with the pilot validation metrics.

## Limitations

This is a research analysis, not a peer-reviewed paper or production energy model. The two years and 19 sites limit extrapolation. Site-level uncertainty is not captured by resampling buildings alone. Very small positive readings make conventional MAPE unstable. Missingness, zero runs and outliers may reflect real behavior or meter issues. Model fit is not evidence of causality. Additional external validation and author review are required before journal submission.

