"""Generate individual-model pilot diagnostics from actual phase-5 predictions."""
import argparse
from pathlib import Path
import pandas as pd
from phase6_final_evaluation import metrics
from phase_extra_all_model_diagnostics import chart, LABELS

def run(input_dir, out):
    records=[]
    for name in LABELS:
        file = "linear_regression" if name=="lr" else name
        frame=pd.read_parquet(input_dir/f"{file}_validation_predictions.parquet")
        for protocol,group in frame.groupby("protocol"):
            if group.empty: raise ValueError(f"No {name}/{protocol} predictions")
            pred=group.predicted_kwh.to_numpy()
            score=metrics(group.electricity_kwh,pred,group.building_id)
            records.append(dict(protocol=protocol,model=name,**score))
            chart(group,pred,score,protocol,name,0,out/name/f"{protocol}_pilot_diagnostics.png",pilot_raw=True)
    pd.DataFrame(records).to_csv(out/"recomputed_metrics.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,default=Path("results/pilot_diagnostics"))
    a=p.parse_args();run(a.input,a.out)
