# Exploratory area-normalized CatBoost target

An additional experiment requested after the original main analysis was complete.
Predict hourly electricity intensity (kWh/m²) using the existing feature set and
the originally selected CatBoost configuration: depth 8, 300 iterations,
learning rate 0.05. Reconstruct total consumption using:

```text
intensity = observed hourly electricity / floor area
predicted hourly electricity = max(0, predicted intensity) × floor area
```

All metrics are computed in the original kWh units. The building-disjoint
partitions, sample, and preprocessing pipeline remain fixed; all floor areas
are positive. This is supplementary exploratory analysis, not a change to the
frozen primary results.

## Validation (79,416 rows; 236 buildings)

| Target | Macro-MAE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Direct kWh | 94.49 | 92.65 | 211.23 | 0.338 |
| Area-normalized | 90.14 | 88.78 | 195.67 | 0.432 |

Macro-MAE decreased approximately 4.6%.

![Validation comparison](../figures/intensity_exploratory/Intensity_Validation_Comparison.png)

## Retrospective building-disjoint test (394,954 rows; 238 buildings)

| Method | Macro-MAE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Direct CatBoost | 91.63 | 91.39 | 209.01 | 0.339 |
| Direct linear baseline | 91.11 | 91.22 | 196.36 | 0.417 |
| Area-normalized CatBoost | 86.61 | 86.07 | 194.99 | 0.425 |

Macro-MAE decreased by 5.49% relative to direct CatBoost. Paired building-level
bootstrap differences (normalized minus comparator) were -5.03 kWh
(95% interval -12.14 to +1.20) versus direct CatBoost and -4.51 kWh
(-9.30 to +0.55) versus the direct linear baseline. Both intervals include zero,
so the point improvement is promising but superiority is not established.

![Retrospective test comparison](../figures/intensity_exploratory/Intensity_Test_Comparison.svg)

**Important:** this is a building-disjoint holdout, but its aggregate outcomes
were already inspected during the primary experiments before the additional
target was proposed. It is not a fresh confirmatory test; an independently
held-out dataset or nested group-validation experiment should verify the finding.
The original frozen results remain unchanged.

## Reproduce

From the repository root with the documented environment and existing
`results/final/final_sample.parquet`, original prediction files and metrics:

```bash
python phase_extra_intensity_validation.py
python phase_extra_intensity_test.py
```
