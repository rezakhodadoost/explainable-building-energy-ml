"""Reproduce the recorded validation models and archive diagnostics for every family.

No held-out test prediction is made here; the original frozen test results remain
unchanged. Each family uses its best archived validation Macro-MAE configuration
(tie-break RMSE), or its original single site-validation configuration. All chart
values derive from refitted models and the same archived split and 2% sample.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from phase6_final_evaluation import SEED, TARGET, FEATURES, split_data, fit_predict

LABELS = {"lr":"Linear Regression", "rf":"Random Forest", "xgb":"XGBoost",
          "lgbm":"LightGBM", "catboost":"CatBoost"}
METRICS = ["Macro_MAE", "MAE", "RMSE", "R2", "WAPE", "MAPE_positive"]
COLOR = {"temporal":"#246477", "building":"#c47b25", "site":"#5f7795"}


def select_validation(data, protocol, reports):
    if protocol == "site":
        data = data[data.hash_bucket < 20].copy()
        splits = json.loads((reports / "site/site_split.json").read_text())
        tr = data[data.site_id.isin(splits["train"])]
        va = data[data.site_id.isin(splits["validation"])]
        assert set(tr.site_id).isdisjoint(va.site_id)
        assert set(tr.building_id).isdisjoint(va.building_id)
        assert not set(va.site_id) & set(splits["test"])
        archived = pd.read_csv(reports / "site/validation_ranking.csv")
        archived["candidate"] = 0
    else:
        tr, va, _ = split_data(data, protocol)
        archived = pd.read_csv(reports / "validation_summary.csv")
        archived = archived[archived.protocol.eq(protocol)]
    selected = archived.sort_values(["Macro_MAE", "RMSE", "candidate"]).drop_duplicates("model")
    if set(selected.model) != set(LABELS):
        raise ValueError(f"Missing archived model family for {protocol}")
    if not (selected.rows.eq(len(va)).all() and selected.buildings.eq(va.building_id.nunique()).all()):
        raise ValueError("Validation partition does not match archived row/building counts")
    if "train_rows" in selected and not selected.train_rows.eq(len(tr)).all():
        raise ValueError("Training partition does not match archived counts")
    if tr.empty or va.empty:
        raise ValueError("Empty partition")
    return tr, va, selected


def chart(va, prediction, score, protocol, name, candidate, out, *, pilot_raw=False):
    color = COLOR[protocol]
    frame = va[["timestamp", "building_id", TARGET]].copy()
    frame["prediction"] = prediction
    frame["residual"] = frame[TARGET] - frame.prediction
    sample = frame.sample(n=min(15000, len(frame)), random_state=SEED)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    # Agreement: both axes transformed identically; all points in sample.
    transform = (lambda v: np.sign(v)*np.log10(1+np.abs(v))) if pilot_raw else (lambda v: np.log10(1+v))
    x = transform(sample[TARGET].to_numpy())
    y = transform(sample.prediction.to_numpy())
    ax = axes[0,0]
    h = ax.hexbin(x, y, gridsize=42, bins="log", cmap="viridis", mincnt=1)
    limit = max(x.max(), y.max())
    lower = min(0,x.min(),y.min()) if pilot_raw else 0
    ax.plot([lower,limit],[lower,limit],"--",color="#ac4a39",linewidth=1)
    xlabel = "Observed hourly signed log10(1 + |kWh|)" if pilot_raw else "log10(1 + observed hourly kWh)"
    ylabel = "Predicted hourly signed log10(1 + |kWh|)" if pilot_raw else "log10(1 + predicted hourly kWh)"
    ax.set(xlabel=xlabel,ylabel=ylabel,
           title="(a) Observed vs. predicted (sample)")
    fig.colorbar(h,ax=ax,label="Counts (log scale)")
    # Residuals: sign retained with transformed axes for wide dynamic range.
    ax=axes[0,1]
    ax.scatter(sample.prediction,sample.residual,s=4,alpha=.20,color=color,rasterized=True)
    ax.axhline(0,color="#ac4a39",linestyle="--",linewidth=1)
    ax.set_xscale("symlog",linthresh=1);ax.set_yscale("symlog",linthresh=1)
    ax.set(xlabel="Predicted hourly kWh (symlog)",ylabel="Observed − predicted kWh (symlog)",
           title="(b) Residuals vs. predicted (sample)")
    ax=axes[1,0]
    resid=frame.residual.to_numpy()
    signed=np.sign(resid)*np.log10(1+np.abs(resid))
    ax.hist(signed,bins=75,color=color,alpha=.85)
    ax.axvline(0,color="#ac4a39",linestyle="--",linewidth=1)
    ax.set(xlabel="sign(error) × log10(1 + |error|)",ylabel="Validation observations",
           title="(c) Residual distribution (all rows)")
    ax=axes[1,1]
    # Choose the building deterministically by maximum row count, not error.
    counts=frame.groupby("building_id").size().sort_index()
    building=counts.idxmax()
    s=frame[frame.building_id.eq(building)].sort_values("timestamp")
    ax.scatter(s.timestamp,s[TARGET],s=9,color="#286477",label="Observed",alpha=.7)
    ax.scatter(s.timestamp,s.prediction,s=9,color="#d97706",label="Predicted",alpha=.7)
    ax.legend(loc="best",fontsize=9)
    ax.set(xlabel="Date (sampled hours)",ylabel="Hourly kWh",
           title=f"(d) Most-sampled validation building: {building}")
    ax.tick_params(axis="x",labelrotation=20)
    version = "Windows sample / Linux refit (raw predictions)" if pilot_raw else f"candidate {candidate}"
    fig.suptitle(f"{LABELS[name]}  |  {protocol.title()} validation  |  {version}\n"
                 f"Macro-MAE={score['Macro_MAE']:.2f} kWh  •  MAE={score['MAE']:.2f} kWh  •  "
                 f"RMSE={score['RMSE']:.2f} kWh  •  R²={score['R2']:.3f}",fontsize=15)
    fig.tight_layout(rect=[0,0,1,.91])
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180,bbox_inches="tight")
    plt.close(fig)
    # Compact indexed-color PNG for repository browsing; plot values and dimensions stay unchanged.
    with Image.open(out) as rendered:
        compact = rendered.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                                    dither=Image.Dither.NONE)
    compact.save(out, optimize=True)


def run(data, protocol, reports, figures, tables, threads=4):
    train, val, selected=select_validation(data,protocol,reports)
    rows=[]
    for name in LABELS:
        ref=selected[selected.model.eq(name)].iloc[0]
        params=json.loads(ref.parameters)
        print(f"{protocol} | {name}: candidate {ref.candidate} refit",flush=True)
        _, pred, score=fit_predict(name,params,train,val,threads)
        record={"protocol":protocol,"model":name,"candidate":int(ref.candidate),
                "parameters":json.dumps(params,sort_keys=True),"train_rows":len(train),**score}
        # Record rather than conceal any reproducibility difference.
        for key in METRICS:
            record[f"archived_{key}"]=float(ref[key])
            record[f"delta_{key}"]=score[key]-float(ref[key])
        record["primary_metrics_match"]=all(np.isclose(score[k],float(ref[k]),rtol=1e-4,atol=1e-5)
                                             for k in ["Macro_MAE","MAE","RMSE","R2","WAPE"])
        chart(val,pred,score,protocol,name,int(ref.candidate),
              figures/name/f"{protocol}_validation_diagnostics.png")
        rows.append(record)
        print(f"  Macro-MAE={score['Macro_MAE']:.5f}; matching archived primary metrics={record['primary_metrics_match']}",flush=True)
    tables.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(tables/f"{protocol}_validation_reproduction.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("results/final/final_sample.parquet"))
    p.add_argument("--reports",type=Path,default=Path("reports"))
    p.add_argument("--figures",type=Path,default=Path("results/all_model_diagnostics/figures"))
    p.add_argument("--tables",type=Path,default=Path("results/all_model_diagnostics/tables"))
    p.add_argument("--protocol",nargs="+",choices=["temporal","building","site"],default=["temporal","building","site"])
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    data=pd.read_parquet(a.data)
    data.timestamp=pd.to_datetime(data.timestamp)
    for protocol in a.protocol:
        run(data,protocol,a.reports,a.figures,a.tables,a.threads)
