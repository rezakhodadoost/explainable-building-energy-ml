"""Exploratory retest of area-normalized CatBoost on the original building holdout.

The original holdout's aggregate outcomes were inspected before this follow-up.
It is building-disjoint, but not a fresh confirmatory test.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase6_final_evaluation import FEATURES, TARGET, split_data, model_factory, metrics, GRIDS, prediction_frame
from phase8_report import paired_interval, group_metrics

data = pd.read_parquet("results/final/final_sample.parquet")
train, val, test = split_data(data, "building")
development = pd.concat([train, val], ignore_index=True)
assert (development.sqm > 0).all() and (test.sqm > 0).all()
out = Path("results/intensity_exploratory")
out.mkdir(parents=True, exist_ok=True)
model = model_factory("catboost", GRIDS["catboost"][0], 4)
model.fit(development[FEATURES], development[TARGET] / development.sqm)
pred = np.maximum(model.predict(test[FEATURES]), 0) * test.sqm.to_numpy()
predictions = prediction_frame(test, pred)
score = metrics(test[TARGET], pred, test.building_id)
base = pd.read_csv("results/final/building/test_metrics.csv")
refs = base[base.experiment.isin(["selected", "linear_baseline"])]
assert len(test) == refs.rows.iloc[0] and len(development) == refs.train_rows.iloc[0]
keys = ["Macro_MAE", "MAE", "RMSE", "R2", "WAPE"]
scores = pd.DataFrame([
    {"method": "Direct CatBoost", **{k: refs[refs.experiment.eq("selected")][k].iloc[0] for k in keys}},
    {"method": "Direct linear baseline", **{k: refs[refs.experiment.eq("linear_baseline")][k].iloc[0] for k in keys}},
    {"method": "Area-normalized CatBoost", **{k: score[k] for k in keys}},
])
scores.to_csv(out / "retrospective_test_comparison.csv", index=False)
comparisons = []
for name in ("selected", "linear_baseline"):
    other = pd.read_parquet(Path("results/final/building") / f"{name}_test_predictions.parquet")
    assert set(zip(predictions.building_id, predictions.timestamp)) == set(zip(other.building_id, other.timestamp))
    result = paired_interval(predictions, other)
    result["comparison"] = name
    comparisons.append(result)
pd.DataFrame(comparisons).to_csv(out / "retrospective_paired_intervals.csv", index=False)
group_metrics(predictions).to_csv(out / "normalized_subgroups.csv", index=False)
print(scores.to_string(index=False), flush=True)
print(pd.DataFrame(comparisons).to_string(index=False), flush=True)
fig, axes = plt.subplots(1,2,figsize=(11,4.2))
for ax,key in zip(axes,["Macro_MAE","RMSE"]):
    values=scores[key]
    bars=ax.bar(["Direct CatBoost","Linear baseline","Intensity × area"],values,
                color=["#246477","#607d8b","#d97706"])
    ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set_ylim(0,values.max()*1.25)
    ax.set_ylabel("kWh");ax.set_title(key.replace("_"," "))
    ax.tick_params(axis="x",labelrotation=12)
fig.suptitle("Exploratory retest • 394,954 held-out rows • not a fresh confirmatory test")
fig.tight_layout()
fig.savefig(out/"Intensity_Test_Comparison.png",dpi=200)
fig.savefig(out/"Intensity_Test_Comparison.svg")
plt.close(fig)
