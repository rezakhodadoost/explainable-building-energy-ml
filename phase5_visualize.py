import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, mean_absolute_error

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    default="linear_regression",
    choices=["linear_regression", "rf", "xgb", "lgbm", "catboost"]
)
args = parser.parse_args()

data = pd.read_parquet(
    f"results/{args.model}_validation_predictions.parquet"
)

data["timestamp"] = pd.to_datetime(data["timestamp"])
data["residual"] = data["electricity_kwh"] - data["predicted_kwh"]

out = Path("results/figures") / args.model
out.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

names = {
    "linear_regression": "Linear Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "catboost": "CatBoost"
}

for protocol, group in data.groupby("protocol"):

    label = f"{names[args.model]} - {protocol.title()} Validation"

    sample = group.sample(
        n=min(20000, len(group)),
        random_state=42
    )

    # Actual versus predicted
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        sample.electricity_kwh,
        sample.predicted_kwh,
        s=5, alpha=0.2, color="#246477"
    )

    low = min(0, group.predicted_kwh.min())
    high = max(group.electricity_kwh.max(), group.predicted_kwh.max())

    ax.plot([low, high], [low, high], "r--", label="Perfect prediction")

    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    r2 = r2_score(group.electricity_kwh, group.predicted_kwh)

    ax.set_xlabel("Actual electricity (kWh)")
    ax.set_ylabel("Predicted electricity (kWh)")
    ax.set_title(f"{label}\nR2 = {r2:.4f}")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out / f"{protocol}_actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    # Residual scatter
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        sample.predicted_kwh,
        sample.residual,
        s=5, alpha=0.2, color="#246477"
    )

    ax.axhline(0, color="red", linestyle="--")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Predicted electricity (kWh)")
    ax.set_ylabel("Actual - Predicted (kWh)")
    ax.set_title(label + " - Residuals")

    fig.tight_layout()
    fig.savefig(out / f"{protocol}_residuals.png", dpi=300)
    plt.close(fig)

    # Error distribution, complete validation set
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        group.residual,
        bins=100,
        color="#246477",
        edgecolor="white",
        log=True
    )

    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Prediction error (kWh)")
    ax.set_ylabel("Frequency (log scale)")
    ax.set_title(label + " - Error Distribution")

    fig.tight_layout()
    fig.savefig(out / f"{protocol}_error_distribution.png", dpi=300)
    plt.close(fig)

    # Building with the largest validation sample
    building = group.building_id.value_counts().index[0]

    series = group[
        group.building_id == building
    ].sort_values("timestamp")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.scatter(
        series.timestamp,
        series.electricity_kwh,
        s=12,
        label="Actual",
        color="#246477"
    )

    ax.scatter(
        series.timestamp,
        series.predicted_kwh,
        s=12,
        label="Predicted",
        color="#d97706",
        alpha=0.7
    )

    ax.set_title(f"{label}\nBuilding: {building}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Electricity (kWh)")
    ax.legend()

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / f"{protocol}_time_comparison.png", dpi=300)
    plt.close(fig)

print(f"Figures saved to: {out}")
