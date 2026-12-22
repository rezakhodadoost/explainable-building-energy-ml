import numpy as np
import pandas as pd

data = pd.read_csv("bdg2/data/meters/raw/electricity.csv")
timestamps = pd.to_datetime(data.pop("timestamp"))

train = data.loc[timestamps.dt.year == 2016]
test = data.loc[timestamps.dt.year == 2017]

records = []

for building in data.columns:
    a = train[building].to_numpy(dtype=float)
    b = test[building].to_numpy(dtype=float)

    a = a[np.isfinite(a) & (a > 0)]
    b = b[np.isfinite(b) & (b > 0)]

    if len(a) < 168:
        continue

    log_a = np.log10(a)
    log_b = np.log10(b)

    q1, q3 = np.percentile(log_a, [25, 75])
    iqr = q3 - q1

    if iqr == 0:
        continue

    lower = q1 - 3 * iqr
    upper = q3 + 3 * iqr

    records.append({
        "building_id": building,
        "lower_kwh": 10 ** lower,
        "upper_kwh": 10 ** upper,
        "train_positive": len(a),
        "test_positive": len(b),
        "train_low_outliers": int((log_a < lower).sum()),
        "train_high_outliers": int((log_a > upper).sum()),
        "test_low_outliers": int((log_b < lower).sum()),
        "test_high_outliers": int((log_b > upper).sum())
    })

result = pd.DataFrame(records)

result.to_csv("results/electricity_outlier_audit.csv", index=False)

print("\n--- OUTLIER AUDIT SUMMARY ---")
print("Buildings evaluated:", len(result))
print("Buildings not evaluated:", len(data.columns) - len(result))
print(result.select_dtypes(include="number").drop(
    columns=["lower_kwh", "upper_kwh"]
).sum().to_string())

print("\n--- TOP 10 BUILDINGS WITH HIGH TRAIN OUTLIERS ---")
print(result.nlargest(10, "train_high_outliers").to_string(index=False))

print("\nSaved: results/electricity_outlier_audit.csv")
