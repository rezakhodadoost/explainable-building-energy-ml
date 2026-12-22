"""Audit whether full-series zero flags inadvertently use future test hours.

Only the final 23 development hours can differ for a 24-hour run threshold.
Fail closed if a retained development row would change when future hours
are excluded; in that case recompute development-only flags before fitting.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from phase6_prepare import zero_flags


def audit(raw, sample, out):
    cutoff = pd.Timestamp("2017-01-01")
    data = pd.read_parquet(sample, columns=["building_id","timestamp","long_zero_24h","hash_bucket","temporal_split"])
    candidates = data[(data.hash_bucket < 20) & data.temporal_split.isin(["train","validation"])
                      & data.long_zero_24h & (data.timestamp >= cutoff - pd.Timedelta(hours=23))]
    columns = ["timestamp"] + sorted(candidates.building_id.unique())
    wide = pd.read_csv(raw, usecols=columns, parse_dates=["timestamp"])
    development = wide[wide.timestamp < cutoff]
    affected = 0
    for building, rows in candidates.groupby("building_id"):
        flags = pd.Series(zero_flags(development[building].to_numpy()), index=development.timestamp)
        actual = flags.reindex(rows.timestamp)
        if actual.isna().any():
            raise ValueError("Unmatched candidate timestamp")
        affected += int((~actual).sum())
    result = {"cutoff": str(cutoff), "threshold_hours": 24, "sampled_flagged_candidates": len(candidates),
              "sampled_development_rows_affected": affected,
              "pass": affected == 0,
              "interpretation": "Temporal sensitivity flags do not change when test hours are excluded" if affected == 0
                                else "Recompute these training flags without test hours before fitting"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(result)
    if affected:
        raise RuntimeError("Future-boundary sensitivity leakage detected")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,default=Path("bdg2/data/meters/raw/electricity.csv"))
    p.add_argument("--sample",type=Path,default=Path("results/final/final_sample.parquet"))
    p.add_argument("--out",type=Path,default=Path("results/final/zero_boundary_audit.json"))
    a=p.parse_args()
    audit(a.raw,a.sample,a.out)
