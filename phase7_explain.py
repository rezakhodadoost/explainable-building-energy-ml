"""Explain the frozen selected models on held-out examples; never tune on explanations."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from phase6_final_evaluation import FEATURES, PROTOCOLS, SEED, split_data

COLORS = {"temporal": "#246477", "building": "#c47b25"}


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def explain(data, directory, protocol, n_shap=384, n_pdp=1200):
    import shap
    train, val, test = split_data(data, protocol)
    model = joblib.load(directory / "selected_model.joblib")
    prep, estimator = model.named_steps["preprocessing"], model.named_steps["model"]
    choice = json.loads((directory / "frozen_selection.json").read_text())
    development = pd.concat([train, val], ignore_index=True)
    # Randomly sampled test rows, seeded and fixed. Model selection is already frozen.
    example = test.sample(n=min(n_shap, len(test)), random_state=SEED)
    X = dense(prep.transform(example[FEATURES]))
    names = prep.get_feature_names_out()
    if choice["model"] == "lr":
        background = dense(prep.transform(development.sample(n=min(128, len(development)), random_state=SEED)[FEATURES]))
        explainer = shap.LinearExplainer(estimator, background)
    else:
        explainer = shap.TreeExplainer(estimator)
    values = explainer(X, check_additivity=False) if choice["model"] != "lr" else explainer(X)
    vals = np.asarray(values.values)
    base_values = np.asarray(values.base_values).reshape(-1)
    if base_values.size == 1: base_values = np.repeat(base_values, len(X))
    raw = np.asarray(estimator.predict(X)).reshape(-1)
    max_error = float(np.max(np.abs(base_values + vals.sum(axis=1) - raw)))
    if not np.allclose(base_values + vals.sum(axis=1), raw, rtol=2e-3, atol=0.1):
        raise RuntimeError(f"SHAP additivity failed; max error {max_error}")
    grouped = {}
    for i, name in enumerate(names):
        feature = name.split("__", 1)[-1]
        if feature.startswith("use_category_"):
            feature = "use_category"
        grouped[feature] = grouped.get(feature, 0) + vals[:, i]
    grouped = pd.DataFrame(grouped)
    importance = grouped.abs().mean().sort_values(ascending=False)
    importance.rename("mean_absolute_SHAP_kwh").rename_axis("feature").to_csv(directory / "shap_importance.csv")
    samples = example[["building_id", "timestamp", "use_category", "site_id"]].reset_index(drop=True)
    samples["raw_prediction_kwh"] = raw
    samples["base_value_kwh"] = base_values
    pd.concat([samples, grouped.add_prefix("shap_")], axis=1).to_csv(directory / "shap_sample_values.csv", index=False)
    by_use = grouped.abs().add_prefix("shap_").groupby(samples["use_category"])
    by_use_mean = by_use.mean()
    by_use_mean.insert(0, "rows", by_use.size())
    by_use_mean.to_csv(directory / "shap_by_use.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.iloc[::-1].plot.barh(ax=ax, color=COLORS[protocol])
    ax.set_xlabel("Mean absolute SHAP value (kWh)")
    ax.set_ylabel("")
    ax.set_title(f"{protocol.title()} | {choice['model']} held-out explanations (n={len(example)})")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"): fig.savefig(directory / f"shap_importance.{ext}", dpi=300)
    plt.close(fig)
    # Beeswarm for encoded features; grouping table above retains categorical sums.
    display_values = shap.Explanation(values=vals, base_values=base_values, data=X,
                                     feature_names=[n.split("__", 1)[-1] for n in names])
    shap.plots.beeswarm(display_values, max_display=14, show=False)
    fig = plt.gcf()
    fig.savefig(directory / "shap_beeswarm.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / "shap_beeswarm.pdf", bbox_inches="tight")
    plt.close(fig)
    summary = {"protocol": protocol, "model": choice["model"], "n_shap": len(example),
               "max_additivity_error_kwh": max_error,
               "raw_predictions_explained": True, "negative_raw_predictions": int((raw < 0).sum()),
               "warning": "SHAP describes model associations before the nonnegative output clipping; not causal effects."}
    (directory / "shap_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
    # PDP with train-defined grid and held-out examples. Curves use the final clipped prediction.
    base = test.sample(n=min(n_pdp, len(test)), random_state=SEED + 1)[FEATURES].copy()
    pdp_rows = []
    features = {"airTemperature": "Air temperature (°C)", "relative_humidity": "Relative humidity (%)",
                "sqm": "Floor area (m²)", "windSpeed": "Wind speed (m/s)"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for (feature, label), ax in zip(features.items(), axes.flat):
        grid = np.unique(development[feature].dropna().quantile(np.linspace(.05, .95, 19)).to_numpy())
        for point in grid:
            modified = base.copy()
            modified[feature] = point
            pred = np.maximum(model.predict(modified), 0)
            pdp_rows.append({"feature": feature, "value": point, "mean_prediction": float(pred.mean()),
                             "q25_prediction": float(np.quantile(pred, .25)),
                             "q75_prediction": float(np.quantile(pred, .75)), "n": len(pred)})
        subset = pd.DataFrame([r for r in pdp_rows if r["feature"] == feature])
        if not subset.empty:
            ax.plot(subset.value, subset.mean_prediction, color=COLORS[protocol], linewidth=2)
            ax.fill_between(subset.value, subset.q25_prediction, subset.q75_prediction, alpha=.12, color=COLORS[protocol])
        ax.set_xlabel(label); ax.set_ylabel("Predicted hourly kWh")
        ax.set_title(feature.replace("_", " ").title())
    fig.suptitle("Partial dependence (shaded: prediction interquartile range, not a confidence interval)")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"): fig.savefig(directory / f"partial_dependence.{ext}", dpi=300)
    plt.close(fig)
    pd.DataFrame(pdp_rows).to_csv(directory / "partial_dependence.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("results/final/final_sample.parquet"))
    p.add_argument("--out", type=Path, default=Path("results/final"))
    p.add_argument("--protocol", choices=PROTOCOLS, nargs="+", default=PROTOCOLS)
    p.add_argument("--n-shap", type=int, default=384)
    p.add_argument("--n-pdp", type=int, default=1200)
    a = p.parse_args()
    data = pd.read_parquet(a.data)
    for protocol in a.protocol:
        explain(data, a.out / protocol, protocol, a.n_shap, a.n_pdp)
