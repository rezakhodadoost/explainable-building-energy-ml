from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

models = {
    "linear_regression": "LR",
    "rf": "RF",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "catboost": "CatBoost"
}

results = []

for filename, name in models.items():

    metrics = pd.read_csv(
        f"results/{filename}_validation.csv"
    )

    predictions = pd.read_parquet(
        f"results/{filename}_validation_predictions.parquet"
    )

    predictions["absolute_error"] = np.abs(
        predictions.electricity_kwh
        - predictions.predicted_kwh
    )

    macro = (
        predictions.groupby(["protocol", "building_id"])
        .absolute_error.mean()
        .groupby("protocol")
        .mean()
    )

    metrics["Macro_MAE"] = metrics.protocol.map(macro)
    metrics["model"] = name

    results.append(metrics)

df = pd.concat(results, ignore_index=True)

df.to_csv("results/model_comparison.csv", index=False)

metrics_to_plot = [
    ("MAE", "MAE (kWh)"),
    ("RMSE", "RMSE (kWh)"),
    ("R2", "R-squared"),
    ("Macro_MAE", "Macro-MAE (kWh)"),
    ("MAPE_positive", "MAPE on Positive Targets (%)"),
    ("WAPE", "WAPE (%)")
]

order = list(models.values())

plt.style.use("seaborn-v0_8-whitegrid")

fig, axes = plt.subplots(2, 3, figsize=(17, 10))
x = np.arange(len(order))
width = 0.36

for i, (metric, title) in enumerate(metrics_to_plot):

    ax = axes.flat[i]

    temporal = (
        df[df.protocol == "temporal"]
        .set_index("model")
        .reindex(order)[metric]
    )

    building = (
        df[df.protocol == "building"]
        .set_index("model")
        .reindex(order)[metric]
    )

    ax.bar(
        x - width / 2, temporal, width,
        color="#246477", label="Temporal"
    )

    ax.bar(
        x + width / 2, building, width,
        color="#d97706", label="Cross-Building"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20)
    ax.set_title(f"({chr(97+i)}) {title}")

    if metric == "MAPE_positive":
        ax.set_yscale("log")
        ax.set_ylabel("Log scale")

    if metric == "R2":
        ax.axhline(0, color="black", linewidth=0.8)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.94),
    ncol=2
)

fig.suptitle(
    "Machine Learning Performance Under Temporal and "
    "Cross-Building Validation",
    fontsize=17
)

fig.tight_layout(rect=[0, 0, 1, 0.88])

out = Path("results/figures/comparison")
out.mkdir(parents=True, exist_ok=True)

fig.savefig(
    out / "all_models_metric_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    out / "all_models_metric_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# Rank models by the primary validation criterion
ranked = df.sort_values(
    ["protocol", "Macro_MAE", "RMSE"]
)

ranked.to_csv(
    "results/model_ranking.csv",
    index=False
)

print("\n--- MODEL RANKING ---")

for protocol, group in ranked.groupby("protocol"):

    print(f"\n{protocol.upper()}")

    print(group[
        ["model", "Macro_MAE", "MAE", "RMSE", "R2", "WAPE"]
    ].to_string(index=False))

    winner = group.iloc[0]

    print("Preferred pilot model:", winner["model"])
    print("Primary criterion: Lowest Macro-MAE")

print("\nComparison figures saved successfully.")
