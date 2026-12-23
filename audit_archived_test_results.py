"""Recompute the archived frozen test results without changing model selection."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from phase6_final_evaluation import (FEATURES, TARGET, GRIDS, split_data, fit_predict, metrics, model_factory, prediction_frame)
from phase8_report import group_metrics, cluster_intervals, paired_interval

METRICS = ["Macro_MAE", "MAE", "RMSE", "R2", "WAPE", "MAPE_positive"]
def run(data_path, reports, out, threads=4):
    data = pd.read_parquet(data_path)
    checks = []
    def compare(label, actual, expected, columns):
        a,b = np.asarray([actual[c] for c in columns],float),np.asarray([expected[c] for c in columns],float)
        ok=bool(np.allclose(a,b,rtol=1e-5,atol=1e-7,equal_nan=True))
        err=float(np.nanmax(np.abs(a-b)))
        checks.append({"check":label,"match":ok,"max_abs_difference":err})
        print(label,ok,err,flush=True)
    ref = pd.read_csv(reports/"test_summary.csv")
    intervals = pd.read_csv(reports/"building_bootstrap_intervals.csv")
    pairs = pd.read_csv(reports/"paired_comparison_intervals.csv")
    for p in ("temporal","building","site"):
        choice=json.loads((reports/p/"frozen_selection.json").read_text())
        if p=="site":
            split=json.loads((reports/p/"site_split.json").read_text())
            sample=data[data.hash_bucket<20]
            train,val,test=[sample[sample.site_id.isin(split[k])] for k in ("train","validation","test")]
            refs=pd.read_csv(reports/p/"test_metrics.csv")
        else:
            train,val,test=split_data(data,p)
            refs=ref[ref.protocol.eq(p)]
        dev=pd.concat([train,val],ignore_index=True)
        predictions={}
        for _, row in refs.iterrows():
            label=row.experiment
            training=dev[~dev.long_zero_24h] if label=="exclude_long_zero_training" else dev
            name=row.model
            params={} if label=="linear_baseline" else choice["parameters"]
            model,pred,score=fit_predict(name,params,training,test,threads)
            compare(f"{p}/{label}/test",score,row,METRICS+["rows","buildings"])
            predictions[label]=prediction_frame(test,pred)
            if label!="selected": continue
            actual_groups=group_metrics(predictions[label])
            expected_groups=pd.read_csv(reports/p/"subgroup_metrics.csv")
            a=actual_groups.merge(expected_groups,on=["group_type","group"],suffixes=("_a","_b"),validate="one_to_one")
            assert len(a)==len(expected_groups)==len(actual_groups)
            for metric in METRICS+["rows","buildings"]:
                compare(f"{p}/subgroups/{metric}",{"v":a[metric+"_a"]},{"v":a[metric+"_b"]},["v"])
            if p=="site": continue
            cis=pd.DataFrame(cluster_intervals(predictions[label])).set_index("metric")
            ci_ref=intervals[intervals.protocol.eq(p)].set_index("metric").loc[cis.index]
            compare(f"{p}/bootstrap",cis,ci_ref,["ci_low","ci_high"])
            # Stored SHAP values: independently re-check their additivity, the
            # raw model predictions, and the published grouped importance.
            shap=pd.read_csv(reports/p/"shap_sample_values.csv",parse_dates=["timestamp"])
            cols=[c for c in shap if c.startswith("shap_")]
            raw=model.predict(shap[["timestamp","building_id"]].merge(test,on=["timestamp","building_id"],validate="one_to_one")[FEATURES])
            compare(f"{p}/SHAP/raw predictions",{"v":raw},{"v":shap.raw_prediction_kwh},["v"])
            compare(f"{p}/SHAP/additivity",{"v":shap[cols].sum(axis=1)+shap.base_value_kwh},{"v":shap.raw_prediction_kwh},["v"])
            imp=pd.read_csv(reports/p/"shap_importance.csv").set_index("feature")
            computed=shap[cols].abs().mean().rename(index=lambda s:s[5:]).reindex(imp.index)
            compare(f"{p}/SHAP/importance",{"v":computed},{"v":imp.mean_absolute_SHAP_kwh},["v"])
            # Recompute PDP on the same held-out covariate sample and grid.
            pdp=pd.read_csv(reports/p/"partial_dependence.csv")
            base=test.sample(n=1200,random_state=43)[FEATURES].copy()
            rows=[]
            for row_p in pdp.itertuples():
                modified=base.copy(); modified[row_p.feature]=row_p.value
                values=np.maximum(model.predict(modified),0)
                rows.append(dict(mean_prediction=values.mean(),q25_prediction=np.quantile(values,.25),q75_prediction=np.quantile(values,.75)))
            compare(f"{p}/PDP",pd.DataFrame(rows),pdp,["mean_prediction","q25_prediction","q75_prediction"])
        if p in ("temporal","building"):
            for label, frame in predictions.items():
                if label=="selected": continue
                actual=paired_interval(predictions["selected"],frame)
                expected=pairs[(pairs.protocol==p)&(pairs.comparator==label)].iloc[0]
                compare(f"{p}/paired/{label}",actual,expected,["selected_minus_comparator_macro_mae","ci_low","ci_high"])
        if p=="building":
            for label,training,evaluate,csv in [
                ("validation",train,val,"validation_comparison.csv"),("retrospective_test",dev,test,"retrospective_test_comparison.csv")]:
                model=model_factory("catboost",GRIDS["catboost"][0],threads)
                model.fit(training[FEATURES],training[TARGET]/training.sqm)
                pred=np.maximum(model.predict(evaluate[FEATURES]),0)*evaluate.sqm.to_numpy()
                score=metrics(evaluate[TARGET],pred,evaluate.building_id)
                expected=pd.read_csv(reports/"intensity_exploratory"/csv).iloc[-1]
                compare(f"intensity/{label}",score,expected,METRICS[:-1])
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(checks).to_csv(out,index=False)
    if not all(c["match"] for c in checks): raise RuntimeError("Archived output mismatch: inspect audit CSV")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("results/final/final_sample.parquet"))
    p.add_argument("--reports",type=Path,default=Path("reports"))
    p.add_argument("--out",type=Path,default=Path("results/audit/test_reproduction.csv"))
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();run(a.data,a.reports,a.out,a.threads)
