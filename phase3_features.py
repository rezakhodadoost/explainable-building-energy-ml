import numpy as np
import pandas as pd
from pathlib import Path
import json

source = Path("results/integrated_bdg2")
output = Path("results/featured_bdg2")
temp = Path("results/featured_bdg2.inprogress")

if output.exists() or temp.exists():
    raise RuntimeError("Check existing feature output directory.")

files = sorted(source.rglob("*.parquet"))

if not files:
    raise RuntimeError("No input Parquet files found.")

total_rows = 0
observed_targets = 0
valid_rh = 0

for i, file in enumerate(files):

    df = pd.read_parquet(file)
    ts = pd.to_datetime(df["timestamp"])

    # Calendar features
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["is_weekend"] = (df.day_of_week >= 5).astype("int8")

    df["season"] = df.month.map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn"
    })

    # Cyclical temporal features
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)

    df["day_sin"] = np.sin(2 * np.pi * df.day_of_week / 7)
    df["day_cos"] = np.cos(2 * np.pi * df.day_of_week / 7)

    df["month_sin"] = np.sin(2 * np.pi * (df.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df.month - 1) / 12)

    # Building area
    df["log_area"] = np.log(df.sqm.where(df.sqm > 0))

    # Relative humidity estimation
    t = df["airTemperature"]
    td = df["dewTemperature"]

    valid = t.notna() & td.notna() & (td <= t)

    rh = 100 * np.exp(
        (17.625 * td) / (243.04 + td)
        - (17.625 * t) / (243.04 + t)
    )

    df["relative_humidity"] = rh.where(valid).clip(0, 100)

    # Cyclical wind direction
    direction = df.windDirection.where(
        df.windDirection.between(0, 360)
    )

    angle = np.deg2rad(direction)

    df["wind_sin"] = np.sin(angle)
    df["wind_cos"] = np.cos(angle)

    # Explicit missing building-use category
    df["use_category"] = df.primaryspaceusage.fillna("Unknown")

    destination = temp / file.relative_to(source)
    destination.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        destination,
        index=False,
        compression="snappy"
    )

    total_rows += len(df)
    observed_targets += int(df.electricity_kwh.notna().sum())
    valid_rh += int(df.relative_humidity.notna().sum())

    if i % 10 == 0:
        print(f"Part {i}: {total_rows:,} rows processed")

assert total_rows == 27684432
assert observed_targets == 26372337

temp.rename(output)

summary = {
    "total_rows": total_rows,
    "observed_targets": observed_targets,
    "valid_relative_humidity": valid_rh,
    "relative_humidity_coverage_pct": 100 * valid_rh / total_rows,
    "features": df.columns.tolist()
}

Path("results/feature_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n--- FEATURE ENGINEERING SUMMARY ---")
print(json.dumps(summary, indent=2))
