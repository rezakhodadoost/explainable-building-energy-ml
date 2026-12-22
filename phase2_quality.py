import numpy as np
import pandas as pd
from pathlib import Path

data = pd.read_csv("bdg2/data/meters/raw/electricity.csv")
data = data.drop(columns=["timestamp"])

def run_lengths(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)

records = []

for building in data.columns:
    values = data[building].to_numpy(dtype=float)

    zeros = run_lengths(values == 0)
    missing = run_lengths(np.isnan(values))

    records.append({
        "building_id": building,
        "zero_hours": int((values == 0).sum()),
        "max_zero_run": int(zeros.max()) if zeros.size else 0,
        "zero_runs_24h": int((zeros >= 24).sum()),
        "zero_runs_168h": int((zeros >= 168).sum()),
        "max_missing_run": int(missing.max()) if missing.size else 0
    })

result = pd.DataFrame(records)

Path("results").mkdir(exist_ok=True)

result.to_csv(
    "results/building_temporal_quality.csv",
    index=False
)

print("\n--- ZERO RUN SUMMARY ---")
print("Buildings:", len(result))
print("Buildings with zeros:", (result.zero_hours > 0).sum())
print("Zero runs >= 24 hours:", result.zero_runs_24h.sum())
print("Zero runs >= 168 hours:", result.zero_runs_168h.sum())

print("\n--- TOP 10 LONGEST ZERO RUNS ---")
print(result.nlargest(10, "max_zero_run").to_string(index=False))

print("\n--- TOP 10 LONGEST MISSING RUNS ---")
print(result.nlargest(10, "max_missing_run").to_string(index=False))

print("\nSaved: results/building_temporal_quality.csv")
