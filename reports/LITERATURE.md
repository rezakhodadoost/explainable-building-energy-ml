# Research context and contribution positioning

## Primary literature

1. Miller, C., et al. (2020). *The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition.* Scientific Data 7, 368. [DOI](https://doi.org/10.1038/s41597-020-00712-x). The source describes the public multi-meter, multi-site hourly dataset and benchmarking applications. Our analysis uses the electricity-meter subset, not the complete meter collection.
2. Wu, C., Zhang, X., Li, Y., Chen, Z., & Zhang, Z. (2026). *Cross-building energy consumption forecasting with deep transfer learning.* Journal of Building Engineering 117, 114695. [DOI](https://doi.org/10.1016/j.jobe.2025.114695). Cross-building knowledge transfer has already been studied; therefore transfer generalization alone is not a novelty claim.
3. Fang, X., et al. (2023). *Transferability investigation of a Sim2Real deep transfer learning framework for cross-building energy prediction.* Energy and Buildings. [DOI](https://doi.org/10.1016/j.enbuild.2023.112968). Building-type and climate-zone variability are relevant to transferability.
4. Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions.* NeurIPS 30. [Proceedings](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). SHAP provides local model-attribution values; their aggregation describes predictive associations.
5. Friedman, J. H. (2001). *Greedy function approximation: A gradient boosting machine.* Annals of Statistics 29(5), 1189–1232. [DOI](https://doi.org/10.1214/aos/1013203451). Partial dependence is a model-interpretation tool, not a causal intervention estimator.
6. *Explainable AI for Energy Prediction and Anomaly Detection in Smart Energy Buildings* (2023). [Authors' paper](https://hardikprabhu.github.io/files/buildsys23-xaibuild.pdf). Prior work already uses explainability in BDG2 energy prediction and anomaly detection, so applying SHAP to this dataset alone is not new.

## Defensible positioning

The contribution of the current experiment is a transparent **comparison of generalization conditions** for a metadata-and-weather-only electricity model: validation-only selection under chronological and building-disjoint protocols, a supplementary site-disjoint check, equal-building weighting, fixed held-out baseline comparison, building-cluster intervals, a prolonged-zero training sensitivity analysis, and model-specific SHAP/PDP diagnostics. The observed selection reversal on held-out buildings is a substantive finding rather than a model-ranking claim.

This is a targeted literature scan, not a systematic review; it does not establish that the combination is unprecedented. Before submission, the authors should broaden the search, compare compatible prediction setups, confirm citations and assess whether additional experiments are required. No claim is made that historical meter-lag models or building-specific transfer methods have been surpassed.
