"""Audit the minimum floor-area SHAP point and visualize additive explanations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run(reports, sample, out):
    source=pd.read_parquet(sample,columns=["building_id","timestamp","sqm","electricity_kwh"])
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),sharey=True)
    for protocol,name,ax in zip(["temporal","building"],["Random Forest","CatBoost"],axes):
        shap=pd.read_csv(reports/protocol/"shap_sample_values.csv",parse_dates=["timestamp"])
        cols=[c for c in shap if c.startswith("shap_")]
        assert np.allclose(shap.base_value_kwh+shap[cols].sum(axis=1),shap.raw_prediction_kwh,atol=1e-7)
        data=shap.merge(source,on=["building_id","timestamp"],validate="one_to_one")
        row=data.loc[data.shap_sqm.idxmin()]
        base=float(row.base_value_kwh); area=float(row.shap_sqm)
        rest=float(row[[c for c in cols if c!="shap_sqm"]].sum())
        pred=float(row.raw_prediction_kwh); actual=float(row.electricity_kwh)
        record={"protocol":protocol,"model":name,"shap_rows":len(data),"min_area_shap_kwh":area,
                "max_area_shap_kwh":float(data.shap_sqm.max()),"building_id":row.building_id,
                "timestamp":row.timestamp,"floor_area_m2":float(row.sqm),"actual_kwh":actual,
                "base_kwh":base,"area_shap_kwh":area,"other_shap_kwh":rest,"raw_prediction_kwh":pred,
                "clipped_prediction_kwh":max(0,pred),"reconstruction_error_kwh":base+area+rest-pred}
        records.append(record)
        xpos=np.arange(5)
        ax.bar(0,base,color="#64748b")
        ax.bar(1,area,bottom=base,color="#c2413b")
        ax.bar(2,rest,bottom=base+area,color="#2c8a61")
        ax.bar(3,pred,color="#246477")
        ax.bar(4,actual,color="#d97706")
        for i,v in enumerate([base,base+area,pred]):
            ax.plot([i+.4,i+1-.4],[v,v],color="#64748b",linestyle="--",linewidth=1)
        for i,value in enumerate([base,area,rest,pred,actual]):
            y=[base,base+area,base+area+rest,pred,actual][i]
            ax.annotate(f"{value:+.2f}" if i in (1,2) else f"{value:.2f}",(i,y),xytext=(0,-13 if i==1 else 5),textcoords="offset points",ha="center",fontsize=10)
        ax.axhline(0,color="#222",linewidth=.9)
        ax.set_xticks(xpos,["SHAP\nbaseline","Floor area\ncontribution","Other features\ncombined","Model raw\nprediction","Observed\nconsumption"],rotation=0)
        ax.set_title(f"{name} | {row.sqm:,.1f} m²\n{row.timestamp:%Y-%m-%d %H:%M}",fontsize=13)
        ax.grid(axis="y",alpha=.22)
        ax.set_ylim(-45,170)
    axes[0].set_ylabel("Hourly electricity / contribution (kWh)")
    fig.suptitle("SHAP floor-area contribution: actual minimum points in the held-out explanation samples",fontsize=15)
    fig.text(.5,.015,"Baseline + feature contributions = raw prediction. Intermediate subtotal is not physical consumption; observed consumption is shown separately.",ha="center",fontsize=10)
    fig.tight_layout(rect=[0,.07,1,.91])
    for ext in ["png","svg"]: fig.savefig(out/f"shap_area_contribution_examples.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(records).to_csv(out/"shap_area_contribution_examples.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports",type=Path,default=Path("reports"))
    p.add_argument("--sample",type=Path,default=Path("results/final/final_sample.parquet"))
    p.add_argument("--out",type=Path,default=Path("reports/figures/shap_audit"))
    a=p.parse_args();run(a.reports,a.sample,a.out)
