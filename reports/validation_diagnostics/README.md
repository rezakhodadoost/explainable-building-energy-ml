# All model families — reproduced validation outputs

These results come from refitting every model family on the same verified BDG2
sample and original validation split. The regenerated sample SHA-256 exactly
matches the archived final-run sample. All 15 model/protocol combinations
reproduce the archived primary metrics (Macro-MAE, MAE, RMSE, R², WAPE)
within a relative tolerance of 1e-4 and absolute tolerance of 1e-5.
No new test predictions, model selection changes, or metrics from uploaded
screenshots were used. The existing final test and exploratory intensity results
remain separate.

- [All-model validation metrics (15 rows)](all_model_validation_summary.csv)
- [Temporal reproduction details](temporal_validation_reproduction.csv)
- [Building-disjoint reproduction details](building_validation_reproduction.csv)
- [Site-disjoint reproduction details](site_validation_reproduction.csv)
- [Sample and metric reproduction check](reproduction_check.json)
- [All model figures](../figures/validation_models/README.md)
- [Original six-metric final-run comparison](../figures/final_model_metrics_comparison.png)

Each family is represented by its archived minimum-Macro-MAE configuration
in temporal/building validation (RMSE tie-break), or the single archived
site-validation setting. The site protocol has a different validation
population and should not be directly ranked against the other protocols.

Each figure shows: (a) observed vs. predicted (seeded sample), (b) residuals
vs. predicted (seeded sample), (c) transformed residual distribution (all
validation rows), and (d) sampled observations for the building with the
most validation rows (selection by count, not performance). The timestamps
in (d) are sampled and are not a continuous hourly series.

## Reproduce

From the repository root, with the original environment:

```bash
python phase1.py
python phase6_prepare.py
python phase_extra_all_model_diagnostics.py --threads 4
```

The plotting script uses committed validation rankings and writes generated
outputs under ignored `results/all_model_diagnostics/`. The archived images
and tables in `reports/` are this run's evidence snapshot. All images are
indexed-color PNGs for efficient repository browsing; no prediction or metric
values were changed in the image export.
