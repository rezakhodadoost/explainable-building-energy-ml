import numpy as np
import pandas as pd

data = pd.read_csv("bdg2/data/meters/raw/electricity.csv")
timestamps = pd.to_datetime(data.pop("timestamp"))

def long_zero_hours(values, threshold):
    mask = values == 0
    edges = np.diff(np.r_[False, mask, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(lengths[lengths >= threshold].sum())

records = []

for year in [2016, 2017]:
    yearly = data.loc[timestamps.dt.year == year]

    for building in yearly.columns:
        values = yearly[building].to_numpy(dtype=float)

        missing = int(np.isnan(values).sum())
        zero24 = long_zero_hours(values, 24)
        zero168 = long_zero_hours(values, 168)

        records.append({
            "year": year,
            "building_id": building,
            "total_hours": len(values),
            "missing_hours": missing,
            "zero_hours": int((values == 0).sum()),
            "flagged_zero_24h": zero24,
            "flagged_zero_168h": zero168
        })

result = pd.DataFrame(records)

result.to_csv(
    "results/building_year_quality.csv",
    index=False
)

for year in [2016, 2017]:
    sub = result[result.year == year]
    total = sub.total_hours.sum()
    missing = sub.missing_hours.sum()

    print(f"\n--- YEAR {year} ---")

    for scenario, flagged in [
        ("S0", 0),
        ("S1", sub.flagged_zero_24h.sum()),
        ("S2", sub.flagged_zero_168h.sum())
    ]:
        excluded = missing + flagged

        print(
            scenario,
            "Flagged zeros:", flagged,
            "Potentially usable:", total - excluded,
            "Excluded percentage:",
            round(100 * excluded / total, 3)
        )

print("\nSaved: results/building_year_quality.csv")
