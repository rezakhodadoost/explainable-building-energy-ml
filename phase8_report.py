"""Aggregate frozen test results, building-cluster intervals and paper-ready figures."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from phase6_final_evaluation import metrics, PROTOCOLS, SEED

COLORS = {"temporal": "#246477", "building": "#c47b25"}


def cluster_intervals(frame, n_boot=1000):
    """Resample buildings, retaining within-building dependence; not site-independent CIs."""
    actual, pred = frame.electricity_kwh, frame.predicted_kwh
    tmp = frame[["building_id"]].copy()
    tmp["abs"] = (actual - pred).abs()
    tmp["sq"] = (actual - pred) ** 2
    tmp["bias"] = pred - actual
    tmp["actual"] = actual
    groups = tmp.groupby("building_id").agg(n=("abs", "size"), abs=("abs", "sum"),
                                             sq=("sq", "sum"), bias=("bias", "sum"), actual=("actual", "sum"))
    arr = groups[["n", "abs", "sq", "bias", "actual"]].to_numpy()
    rng = np.random.default_rng(SEED)
    records = []
    for _ in range(n_boot):
        sample = arr[rng.integers(0, len(arr), len(arr))]
        n, ab, sq, bias, actual_sum = sample.sum(axis=0)
        records.append([np.mean(sample[:, 1] / sample[:, 0]), ab/n, np.sqrt(sq/n), bias/n,
                        100 * ab / actual_sum if actual_sum > 0 else np.nan])
    boot = np.asarray(records)
    return [{"metric": col, "ci_low": float(np.nanquantile(boot[:, i], .025)),
             "ci_high": float(np.nanquantile(boot[:, i], .975)),
             "bootstrap_replicates": n_boot, "clusters": len(groups)}
            for i, col in enumerate(["Macro_MAE", "MAE", "RMSE", "bias_kwh", "WAPE"])]


def paired_interval(selected, other, n_boot=1000):
    keys = ["timestamp", "building_id"]
    a = selected[keys + ["electricity_kwh", "predicted_kwh"]].merge(
        other[keys + ["electricity_kwh", "predicted_kwh"]], on=keys,
        suffixes=("_selected", "_comparison"), validate="one_to_one")
    assert len(a) == len(selected) == len(other)
    assert np.array_equal(a.electricity_kwh_selected, a.electricity_kwh_comparison)
    a["diff"] = ((a.electricity_kwh_selected - a.predicted_kwh_selected).abs()
                 - (a.electricity_kwh_selected - a.predicted_kwh_comparison).abs())
    means = a.groupby("building_id")["diff"].mean().to_numpy()
    rng = np.random.default_rng(SEED)
    boot = np.array([means[rng.integers(0, len(means), len(means))].mean() for _ in range(n_boot)])
    return {"selected_minus_comparator_macro_mae": float(means.mean()),
            "ci_low": float(np.quantile(boot, .025)), "ci_high": float(np.quantile(boot, .975)),
            "clusters": len(means), "bootstrap_replicates": n_boot}


def group_metrics(frame):
    df = frame.copy()
    df["season"] = df.timestamp.dt.month.map({12: "DJF", 1: "DJF", 2: "DJF",
                                              3: "MAM", 4: "MAM", 5: "MAM",
                                              6: "JJA", 7: "JJA", 8: "JJA",
                                              9: "SON", 10: "SON", 11: "SON"})
    rows = []
    for column in ("site_id", "use_category", "season", "long_zero_24h", "weather_available"):
        for value, group in df.groupby(column, dropna=False):
            row = metrics(group.electricity_kwh, group.predicted_kwh, group.building_id)
            row.update(group_type=column, group=str(value), small_group=row["buildings"] < 10)
            rows.append(row)
    return pd.DataFrame(rows)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def run(out):
    tables, ranks, confidence, pairs = [], [], [], []
    for protocol in PROTOCOLS:
        d = out / protocol
        selected = pd.read_parquet(d / "selected_test_predictions.parquet")
        selected.timestamp = pd.to_datetime(selected.timestamp)
        ranks.append(pd.read_csv(d / "validation_ranking.csv"))
        scores = pd.read_csv(d / "test_metrics.csv")
        tables.append(scores)
        ci = pd.DataFrame(cluster_intervals(selected))
        ci["protocol"] = protocol
        confidence.append(ci)
        groups = group_metrics(selected)
        groups["protocol"] = protocol
        groups.to_csv(d / "subgroup_metrics.csv", index=False)
        for label in ("linear_baseline", "exclude_long_zero_training"):
            f = d / f"{label}_test_predictions.parquet"
            if f.exists():
                result = paired_interval(selected, pd.read_parquet(f))
                result.update(protocol=protocol, comparator=label)
                pairs.append(result)
        sample = selected.sample(n=min(30000, len(selected)), random_state=SEED)
        fig, ax = plt.subplots(figsize=(6, 6))
        actual, pred = sample.electricity_kwh, sample.predicted_kwh
        ax.hexbin(np.log10(1+actual), np.log10(1+pred), gridsize=55, mincnt=1, bins="log", cmap="viridis")
        limit = max(np.log10(1+actual.max()), np.log10(1+pred.max()))
        ax.plot([0, limit], [0, limit], linestyle="--", color="#b4503d")
        ax.set(xlabel="log10(1 + observed hourly kWh)", ylabel="log10(1 + predicted hourly kWh)",
               title=f"{protocol.title()} independent test")
        save(fig, d / "test_observed_predicted")
        for group_type in ("site_id", "use_category", "season"):
            t = groups.loc[groups.group_type.eq(group_type)].sort_values("Macro_MAE")
            fig, ax = plt.subplots(figsize=(9, max(4, .33 * len(t))))
            labels = [f"{g} (n={b} buildings)" + ("*" if small else "") for g,b,small in
                      zip(t.group,t.buildings,t.small_group)]
            ax.barh(labels, t.Macro_MAE, color=COLORS[protocol], alpha=.85)
            ax.set_xlabel("Building-macro MAE (kWh)")
            ax.set_title(f"{protocol.title()} test | {group_type} (* <10 buildings)")
            save(fig, d / f"test_by_{group_type}")
    test = pd.concat(tables, ignore_index=True)
    rank = pd.concat(ranks, ignore_index=True)
    ci = pd.concat(confidence, ignore_index=True)
    test.to_csv(out / "test_summary.csv", index=False)
    rank.to_csv(out / "validation_summary.csv", index=False)
    ci.to_csv(out / "building_bootstrap_intervals.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired_comparison_intervals.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    best = rank.sort_values("Macro_MAE").groupby(["protocol","model"], as_index=False).first()
    for p, ax in zip(PROTOCOLS, axes):
        sub = best[best.protocol.eq(p)].sort_values("Macro_MAE")
        ax.barh(sub.model, sub.Macro_MAE, color=COLORS[p]); ax.invert_yaxis()
        ax.set_xlabel("Validation building-macro MAE (kWh)")
        ax.set_title(p.title())
    save(fig, out / "validation_model_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    selected = test[test.experiment.eq("selected")].set_index("protocol").reindex(PROTOCOLS)
    for ax, measure in zip(axes, ["Macro_MAE","RMSE"]):
        intervals = ci[ci.metric.eq(measure)].set_index("protocol").reindex(PROTOCOLS)
        center = selected[measure].to_numpy()
        err = np.maximum(0, np.stack([center - intervals.ci_low.to_numpy(), intervals.ci_high.to_numpy()-center]))
        ax.bar(PROTOCOLS, center, color=[COLORS[p] for p in PROTOCOLS])
        ax.errorbar(PROTOCOLS, center, yerr=err, fmt="none", capsize=4, color="#263238")
        ax.set_ylabel(f"{measure} (kWh)")
        ax.set_title("Independent test • 95% building bootstrap")
    save(fig, out / "independent_test_metrics")
    print(test.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/final"))
    run(p.parse_args().out)
