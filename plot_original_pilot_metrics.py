"""Replot the original Windows phase-5 terminal metrics; no model refit.

Macro_MAE was printed to six decimal places by phase5_compare_models.py.
The remaining metrics were captured from the individual model terminal logs.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["LR", "RF", "XGBoost", "LightGBM", "CatBoost"]
METRICS = [("MAE","MAE (kWh)"), ("RMSE","RMSE (kWh)"), ("R2","R-squared"),
           ("Macro_MAE","Macro-MAE (kWh)"),("MAPE_positive","MAPE on Positive Targets (%)"),("WAPE","WAPE (%)")]

def plot(source, out, *, rerun=False):
    df = pd.read_csv(source)
    if df.duplicated(["protocol","model"]).any() or set(zip(df.protocol,df.model)) != {(p,m) for p in ("temporal","building") for m in ORDER}:
        raise ValueError("Expected five distinct models per pilot protocol")
    expected = {"temporal":(219123,43386),"building":(369174,79351)}
    for protocol, (train, validation) in expected.items():
        sub = df[df.protocol.eq(protocol)]
        if not (sub.train_rows.eq(train).all() and sub.validation_rows.eq(validation).all()):
            raise ValueError("Not the original Windows pilot sample")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig,axes=plt.subplots(2,3,figsize=(17,10))
    x=np.arange(len(ORDER)); width=.36
    for i,(metric,title) in enumerate(METRICS):
        ax=axes.flat[i]
        for j,(protocol,label,color) in enumerate([("temporal","Temporal","#246477"),("building","Cross-Building","#d97706")]):
            v=df[df.protocol.eq(protocol)].set_index("model").reindex(ORDER)[metric].to_numpy(dtype=float)
            if not np.isfinite(v).all(): raise ValueError(metric)
            ax.bar(x+(j-.5)*width,v,width,color=color,label=label)
        ax.set_xticks(x,ORDER,rotation=20)
        ax.set_title(f"({chr(97+i)}) {title}")
        if metric=="MAPE_positive":
            ax.set_yscale("log");ax.set_ylabel("Log scale")
        if metric=="R2": ax.axhline(0,color="black",linewidth=.8)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.94),ncol=2)
    fig.suptitle("Machine Learning Performance Under Temporal and Cross-Building Validation",fontsize=17)
    caption = ("Windows sample re-run on Linux (527,935 sampled rows; un-clipped predictions; refitted metrics)." if rerun else "Original Windows pilot (527,935 sampled rows; un-clipped predictions; logged metrics). Not the final run.")
    fig.text(.5,.015,caption,ha="center",fontsize=10)
    fig.tight_layout(rect=[0,.035,1,.88])
    out.parent.mkdir(parents=True,exist_ok=True)
    for ext in (".png",".svg",".pdf"): fig.savefig(out.with_suffix(ext),dpi=220,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=root/"reports/pilot/windows_original_validation.csv")
    p.add_argument("--output",type=Path,default=root/"reports/figures/pilot/windows_original_metrics_replotted")
    p.add_argument("--rerun",action="store_true",help="Label a Linux refit of the Windows microsecond sample, rather than original console metrics")
    a=p.parse_args();plot(a.input,a.output,rerun=a.rerun)
