"""Exploratory site-disjoint robustness check using the 2% sample.

The primary temporal/building results are already fixed. This is a separate
supplementary evaluation, not independent external validation of those results.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from phase6_final_evaluation import GRIDS, fit_predict, SEED
from phase8_report import group_metrics, cluster_intervals


def run(data, out, threads=4):
    data = data[data.hash_bucket < 20].copy()
    sites = np.random.default_rng(SEED).permutation(sorted(data.site_id.unique()))
    n = len(sites)
    if n < 6:
        raise ValueError("At least six sites are required")
    nval = max(1, int(round(n*.15)))
    ntest = max(1, int(round(n*.15)))
    train_sites, val_sites, test_sites = sites[:n-nval-ntest], sites[n-nval-ntest:n-ntest], sites[n-ntest:]
    groups = [set(train_sites), set(val_sites), set(test_sites)]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i+1, 3))
    train, val, test = [data[data.site_id.isin(x)] for x in groups]
    assert set(train.building_id).isdisjoint(test.building_id)
    assert set(val.building_id).isdisjoint(test.building_id)
    out.mkdir(parents=True, exist_ok=True)
    split = {"train": list(train_sites), "validation": list(val_sites), "test": list(test_sites),
             "sampling_permille": 20, "status": "exploratory supplementary holdout",
             "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test)}
    (out / "site_split.json").write_text(json.dumps(split, indent=2))
    records = []
    for name in GRIDS:
        params = GRIDS[name][0]
        print(f"Site validation: {name}", flush=True)
        _, _, score = fit_predict(name, params, train, val, threads)
        score.update(model=name, parameters=json.dumps(params,sort_keys=True))
        records.append(score)
    ranking = pd.DataFrame(records).sort_values(["Macro_MAE", "RMSE","model"])
    ranking.to_csv(out / "validation_ranking.csv", index=False)
    winner = ranking.iloc[0]
    choice = {"model":winner.model,"parameters":json.loads(winner.parameters),
              "criterion":"lowest validation Macro-MAE, tie-break RMSE"}
    (out / "frozen_selection.json").write_text(json.dumps(choice,indent=2))
    dev = pd.concat([train,val],ignore_index=True)
    outputs = []
    for label, name, params in [("selected",choice["model"],choice["parameters"]),("linear_baseline","lr",{})]:
        if label == "linear_baseline" and choice["model"] == "lr":
            continue
        _, pred, score = fit_predict(name,params,dev,test,threads)
        score.update(experiment=label,model=name,protocol="site",train_rows=len(dev))
        outputs.append(score)
        if label == "selected":
            predictions = test.copy()
            predictions["predicted_kwh"] = pred
            group_metrics(predictions).to_csv(out/"subgroup_metrics.csv",index=False)
            pd.DataFrame(cluster_intervals(predictions)).to_csv(out/"building_bootstrap_intervals.csv",index=False)
    pd.DataFrame(outputs).to_csv(out/"test_metrics.csv",index=False)
    print(split)
    print(pd.DataFrame(outputs).to_string(index=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("results/final/final_sample.parquet"))
    p.add_argument("--out",type=Path,default=Path("results/final/site"))
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    run(pd.read_parquet(a.data),a.out,a.threads)
