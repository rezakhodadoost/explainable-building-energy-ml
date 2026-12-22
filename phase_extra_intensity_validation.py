"""Exploratory area-normalized target on existing building validation only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phase6_final_evaluation import FEATURES, TARGET, split_data, model_factory, metrics, GRIDS
data=pd.read_parquet("results/final/final_sample.parquet")
train,val,_=split_data(data,"building")
assert (train.sqm>0).all() and (val.sqm>0).all(), "Positive floor area required"
params=GRIDS["catboost"][0]
out=Path("results/intensity_exploratory");out.mkdir(parents=True,exist_ok=True)
model=model_factory("catboost",params,4)
model.fit(train[FEATURES],train[TARGET]/train.sqm)
pred=np.maximum(model.predict(val[FEATURES]),0)*val.sqm.to_numpy()
score=metrics(val[TARGET],pred,val.building_id)
base=pd.read_csv("results/final/building/validation_ranking.csv")
base=base[(base.model=="catboost")&(base.candidate==0)].iloc[0].to_dict()
assert len(val)==base["rows"] and len(train)==base["train_rows"]
keys=["Macro_MAE","MAE","RMSE","R2","WAPE"]
scores=pd.DataFrame([{"method":"Direct kWh target",**{k:base[k] for k in keys}},{"method":"Area-normalized kWh/m² target",**{k:score[k] for k in keys}}])
scores.to_csv(out/"validation_comparison.csv",index=False)
print(scores.to_string(index=False),flush=True)
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,key in zip(axes,["Macro_MAE","RMSE"]):
    values=scores[key]
    bars=ax.bar(["Direct kWh","Intensity × area"],values,color=["#246477","#d97706"])
    ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set_ylim(0,values.max()*1.25)
    ax.set_ylabel("kWh")
    ax.set_title(key.replace("_"," "))
fig.suptitle("Exploratory building-disjoint validation (79,416 rows; no test evaluation)")
fig.tight_layout()
fig.savefig(out/"Intensity_Validation_Comparison.png",dpi=200)
plt.close(fig)
