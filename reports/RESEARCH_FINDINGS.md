# Research findings: explainable hourly building electricity prediction
**Evidence report — BDG2, 2016–2017. Experimental run: 22 December 2026.**

## Draft abstract

Accurate electricity estimation for buildings without historical metering is complicated by heterogeneous building characteristics and temporal distribution shifts. We evaluated five regression families on verified hourly electricity, building metadata and weather records from the Building Data Genome Project 2. Nine configurations were compared using building-macro mean absolute error under a chronological and a building-disjoint validation protocol. Models chosen by validation were refitted on development data and evaluated on separate deterministic approximately 10% test samples. Random Forest achieved a building-macro MAE of 41.21 kWh (95% building-bootstrap interval 37.29–45.46), with R² = 0.520, on 1,325,762 temporal test observations. CatBoost achieved 91.63 kWh (71.61–115.96) and R² = 0.339 across 394,954 observations in 238 held-out buildings; linear regression attained comparable macro-MAE and higher R² in that protocol. A supplementary site-disjoint experiment selected linear regression, with macro-MAE 130.53 kWh across 75,857 sampled observations in three held-out sites. SHAP attributions ranked floor area and use category highest for both primary models, while partial dependence described nonlinear area and weather associations. Excluding sustained zero runs from training reduced chronological test macro-MAE but did not yield a clear analogous improvement in the building-disjoint task. These findings emphasize the need to distinguish future-time from unseen-building evaluation, retain simple baselines, and report variation across buildings rather than rely on a single aggregate accuracy score.

## 1. Data provenance and quality
The [provider publication](https://doi.org/10.1038/s41597-020-00712-x) describes the full BDG2 collection. In this experiment we verified three official raw CSVs against their expected SHA-256 digests (see the repository's `manifest.json`). We exclusively model hourly electricity in kWh. We joined building metadata by building ID and weather by site ID and timestamp. There are no duplicate building IDs or duplicate weather keys.

| Audit item | Verified count |
|---|---:|
| Buildings in metadata | 1,636 |
| Electricity-meter building columns | 1,578 |
| Sites | 19 |
| Hourly timestamps | 17,544 |
| Potential electricity cells | 27,684,432 |
| Finite nonnegative observed values | 26,372,337 |
| Missing cells | 1,312,095 |
| Zero readings | 1,159,758 |
| Readings in zero runs of ≥24 hours | 1,024,246 |
| Negative, infinite and invalid numeric readings | 0 |

The primary policy retains valid observed zeros and excludes missing targets. Long zero runs can represent physical inactivity or meter artifacts; their effect is evaluated separately, and flags are never model features. Weather coverage in the retained final sample is 99.674%. Median imputation uses development/training data only. The annual electricity intensity QA output includes complete, nonnegative years only; this target-derived intensity is excluded from all predictor features.

## 2. Experimental protocols and reproducibility

- **Chronological:** Jan–Oct 2016 training, Nov–Dec 2016 validation, calendar 2017 test. 1,519 of 1,552 sampled test buildings also occur in development; 33 do not. This is a future-time experiment across the original building population, not a pure known-building-only experiment.
- **Building-disjoint:** Seed 42 and 70/15/15 partition of sorted electricity building IDs into train, validation and test. Among sampled observed records, 1,337 development and 238 test buildings have zero overlap. All periods are allowed; this is a building-transfer task rather than simultaneous future-time transfer.
- **Exploratory site-disjoint:** Seed 42 partitions 19 site labels as 13 train, 3 validation and 3 test. Test sites: Bobcat, Peacock, Hog. No test site occurs in development. This supplementary task uses a 2% sample and is not directly numerically comparable to the primary 10% test assessments.
- **Sampling:** `hash_pandas_object([building_id, timestamp]) % 1000`. Development threshold <20; primary held-out test threshold <100. The 527,799-row pilot sample follows the prior sampling scheme, but its exact count differs from the previous Windows run; the environment and this parquet's SHA-256 are recorded.
- **Predictors:** gross floor area, primary use, air temperature, relative humidity derived from temperature and dew point, wind speed, cyclic hour/day/month, weekend. Building/site identity, actual electricity, target-derived annual EUI and lagged target information are not features.
- **Preprocessing:** median imputation, one-hot encoding with unknown values ignored, numeric scaling for linear regression; fitting within each training partition only. No test data enters preprocessing, hyperparameter selection or fit.
- **Selection:** evaluate five model families and nine predefined configurations in each primary validation protocol; freeze the minimum Macro-MAE choice (RMSE tie-break), then refit with train+validation data and test. All predictions are clipped to zero if negative. This rule is identical for the validation and independent test steps.

## 3. Validation model ranking

For each family, the table below reports its lowest validation Macro-MAE configuration; final results are in [validation_summary.csv](validation_summary.csv).

| Model | Temporal macro-MAE (kWh) | Building-disjoint macro-MAE (kWh) |
|---|---:|---:|
| Linear regression | 88.69 | 101.66 |
| Random Forest | **36.38** | 116.76 |
| XGBoost | 60.49 | 105.59 |
| LightGBM | 57.80 | 104.68 |
| CatBoost | 65.50 | **94.49** |

Temporal selection: RF with 80 trees, depth 16, minimum 10 samples per leaf. Building selection: CatBoost with 300 iterations, depth 8, learning rate 0.05. Both were the original pilot configurations, even though alternatives were considered. This avoids claiming improvement from hyperparameter search when the original setting actually wins.

![Validation comparison](figures/validation_model_comparison.svg)

## 4. Independent primary test results

| Protocol | Experiment | Macro-MAE | MAE | RMSE | R² | WAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| Temporal | Selected Random Forest | 41.21 | 40.89 | 219.29 | 0.520 | 29.69 |
| Temporal | Linear baseline | 93.61 | 93.47 | 268.82 | 0.279 | 67.87 |
| Temporal | Exclude long-zero training hours | 39.39 | 38.96 | 213.23 | 0.546 | 28.29 |
| Building | Selected CatBoost | 91.63 | 91.39 | 209.01 | 0.339 | 69.62 |
| Building | Linear baseline | 91.11 | 91.22 | 196.36 | 0.417 | 69.48 |
| Building | Exclude long-zero training hours | 92.53 | 92.40 | 210.25 | 0.331 | 70.38 |

All absolute errors are in kWh. Macro-MAE first averages each building's hourly absolute errors, then averages buildings equally. MAE weights all evaluated observations equally. RMSE gives large errors greater influence. R² is the ordinary coefficient of determination, not percent accuracy. WAPE uses the sum of absolute error divided by total actual consumption. Positive-only MAPE is recorded with its coverage but not used for selection: 62,749 temporal and 11,851 building test observations have positive readings below 0.1 kWh. The tiny denominators produce extremely large MAPE values even when absolute errors are moderate.

![Independent results](figures/independent_test_metrics.svg)

The temporal selected RF has a 95% building-cluster bootstrap interval of [37.29, 45.46] kWh for Macro-MAE. The building CatBoost interval is [71.61, 115.96]. For selected-minus-linear paired Macro-MAE, RF improves by 52.40 kWh (interval for difference −58.26 to −46.65). In the building test, CatBoost is 0.52 kWh worse on the point estimate (−7.62 to 9.79), which does not establish a clear difference. These intervals resample buildings, not independent climate sites, and are not prediction intervals.

The much lower temporal test R² than validation R² (0.520 versus 0.836), alongside the wide temporal RMSE interval, is consistent with difficult high-error cases and distribution differences. This does not isolate a causal source of shift. Error results are preserved rather than filtering difficult cases or choosing a winner using test outcomes.

### 4.1 Prolonged-zero sensitivity
Both sensitivity variants use the validation-selected model and identical test rows; only rows in sustained zero runs (≥24 consecutive observed zero hours) are removed from the development/training set. Temporally, selected-minus-exclusion Macro-MAE was +1.82 kWh (95% paired interval 0.46 to 3.52): excluding long-zero training readings improved the measured test result. In building transfer it was −0.90 kWh (−3.80 to 1.75), so that pattern did not establish a consistent advantage. All valid test zeros remain. A boundary audit recomputed the flags using 2016 only: ten flagged sampled development hours near the cutoff were checked, and zero sampled flags changed. This is a sensitivity experiment, not justification for retroactively changing the primary model after test inspection.

### 4.2 Supplementary site transfer
Validation selected linear regression among five default configurations on site-disjoint data. In 75,857 test readings from 231 buildings in Bobcat, Peacock and Hog, Macro-MAE was 130.53 kWh, MAE 130.17 kWh, RMSE 313.11 kWh, R² 0.318, WAPE 64.69%. The small number of held-out sites and different test sample prohibit sweeping geographical generalization claims.

## 5. Heterogeneity by building type, site, season
The per-protocol [temporal](temporal/subgroup_metrics.csv), [building](building/subgroup_metrics.csv) and [site](site/subgroup_metrics.csv) tables report rows, building counts, Macro-MAE, MAE, RMSE, R², WAPE, positive-MAPE coverage, bias, and a flag for groups with fewer than 10 buildings.

Among temporal building-use groups with at least 10 buildings, healthcare has Macro-MAE 78.30 kWh (26 buildings), versus parking 14.86 kWh (23). Among building-disjoint groups, education has Macro-MAE 135.68 kWh (93 buildings), while lodging/residential has 34.63 kWh (24). Raw kWh errors are partly confounded by floor area and consumption scale; rankings do not imply a causal effect of building use.

![Building-disjoint performance by use](figures/building/test_by_use_category.svg)

Site subgroup figures describe performance at sites within the two main protocols. A separate site-disjoint test is provided above; they must not be conflated.

## 6. Explainability
Tree SHAP was calculated on 384 reproducibly sampled held-out rows for each frozen primary model. For the one-hot use category, attributions were summed at category level before absolute values were averaged. The SHAP addition identity was verified against raw model predictions; maximum absolute reconstruction errors were approximately 4.62×10⁻¹¹ kWh (RF) and 1.82×10⁻¹² kWh (CatBoost). Five CatBoost sample predictions were negative before clipping, explicitly distinguished from the final clipped prediction.

| Grouped feature | Temporal mean abs SHAP (kWh) | Building mean abs SHAP (kWh) |
|---|---:|---:|
| Floor area | 127.60 | 109.49 |
| Primary use | 29.35 | 36.76 |
| Air temperature | 9.62 | 6.30 |
| Hour cosine | 7.71 | 9.98 |

![Temporal SHAP](figures/temporal/shap_importance.svg)

![Building SHAP](figures/building/shap_importance.svg)

Floor area is the dominant attribution in both samples, followed by building use. This is unsurprising for absolute whole-building kWh; it may reflect scale and partly identify buildings in the temporal task. SHAP provides model associations rather than causal effects, and mean-absolute magnitudes depend on the sampled population and model.

Partial dependence is evaluated over development-data 5th–95th percentile feature grids on up to 1,200 held-out covariate rows. The plots use the clipped output. The shaded range is the interquartile range of predictions, not a confidence interval. Marginal variation can construct combinations of correlated covariates that are uncommon in the real data; physical interpretations require care.

![Temporal partial dependence](figures/temporal/partial_dependence.svg)

![Building partial dependence](figures/building/partial_dependence.svg)

## 7. Limitations and conclusion
- Fixed, reproducible samples provide substantial evidence but not exhaustive tests on every eligible reading; the 2% development sampling can reduce rare-event coverage.
- Temporal and building results concern different holdout distributions, and some underlying observations are shared across the protocols. Their metric difference is descriptive, not a paired treatment effect.
- Cross-building performance is weak relative to temporal validation; even linear regression can outperform the more complex selected model on the independent test. Generalization is not guaranteed by validation rankings.
- Sites are geographically and institutionally limited; site-disjoint robustness is supplementary, not independent external dataset validation. Dataset GEPIII partially overlaps BDG2.
- SHAP and PDP explain statistical associations, not causal responses or energy savings. We use observed concurrent weather, not an independently validated forecast horizon.
- The model uses an electricity target, not total building energy performance or peak heating/cooling demand. No measured economic savings are established.

The main research finding is **a generalization gap and ranking instability** between chronological and building-disjoint evaluation. A more complex model is not automatically more transferable, and careful handling of sustained zero readings can affect results differently by protocol. The open-data reproducible analysis package supports manuscript drafting; literature breadth, author review and external validation remain necessary before a submission or deployment.

## References
See [LITERATURE.md](LITERATURE.md). Primary dataset: Miller et al. (2020), Scientific Data, https://doi.org/10.1038/s41597-020-00712-x. SHAP: Lundberg & Lee (2017), [NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). Partial dependence: Friedman (2001), https://doi.org/10.1214/aos/1013203451.

