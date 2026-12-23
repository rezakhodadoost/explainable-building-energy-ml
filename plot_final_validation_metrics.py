"""Generate six-panel comparison from the archived final-run validation metrics.

For each model family and protocol, choose its lowest validation Macro-MAE
configuration (tie-break: RMSE, then candidate ID). No test data are used.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_ORDER = {"lr": "LR", "rf": "RF", "xgb": "XGBoost",
               "lgbm": "LightGBM", "catboost": "CatBoost"}
METRICS = [("MAE", "MAE (kWh)"), ("RMSE", "RMSE (kWh)"),
           ("R2", "R²"), ("Macro_MAE", "Macro-MAE (kWh)"),
           ("MAPE_positive", "MAPE on positive targets (%)"), ("WAPE", "WAPE (%)")]


def plot(input_csv, output):
    data = pd.read_csv(input_csv)
    required = {"protocol", "model", "candidate"} | {key for key, _ in METRICS}
    missing = required - set(data)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    selected = (data.sort_values(["Macro_MAE", "RMSE", "candidate"])
                .drop_duplicates(["protocol", "model"]))
    protocols = ["temporal", "building"]
    expected = {(p, m) for p in protocols for m in MODEL_ORDER}
    if set(zip(selected.protocol, selected.model)) != expected:
        raise ValueError("Both primary validation protocols must contain all five model families")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    for i, (metric, title) in enumerate(METRICS):
        ax = axes.flat[i]
        for j, (protocol, label, color) in enumerate(
                [("temporal", "Temporal", "#246477"),
                 ("building", "Cross-building", "#d97706")]):
            values = (selected[selected.protocol.eq(protocol)].set_index("model")
                      .reindex(MODEL_ORDER)[metric].to_numpy(dtype=float))
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {metric} in {protocol}")
            if metric == "MAPE_positive" and (values <= 0).any():
                raise ValueError("Log MAPE panel requires positive metric values")
            ax.bar(x + (j - .5) * width, values, width, color=color, label=label)
        ax.set_xticks(x, list(MODEL_ORDER.values()), rotation=20)
        ax.set_title(f"({chr(97+i)}) {title}", fontsize=13)
        if metric == "MAPE_positive":
            ax.set_yscale("log")
            ax.set_ylabel("Log scale")
        if metric == "R2":
            ax.axhline(0, color="black", linewidth=.8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2)
    fig.suptitle("Final-run model comparison on validation data", fontsize=18)
    fig.text(.5, .025, "Each family: minimum validation Macro-MAE configuration; MAPE is positive-target only. No test data.",
             ha="center", fontsize=11, color="#475569")
    fig.tight_layout(rect=[0, .055, 1, .88])
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".svg"):
        fig.savefig(output.with_suffix(ext), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(selected[["protocol", "model", "candidate", "Macro_MAE", "R2"]].to_string(index=False))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "reports" / "validation_summary.csv")
    parser.add_argument("--output", type=Path, default=root / "reports" / "figures" / "final_model_metrics_comparison")
    args = parser.parse_args()
    plot(args.input, args.output)
