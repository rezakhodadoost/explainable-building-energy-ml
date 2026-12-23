from pathlib import Path
import argparse
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser(description="Reproduce pilot sampling with explicit timestamp hash resolution.")
parser.add_argument("--timestamp-hash-unit", choices=["ns", "us"], default="us", help="us reproduces original Windows row counts; ns reproduces the final-run development sampling design")
args = parser.parse_args()

source = Path("results/featured_bdg2")

manifest = pd.read_csv("results/cross_building_split.csv")
mapping = manifest.set_index("building_id")["split"].to_dict()

columns = [
    "timestamp", "building_id", "site_id",
    "electricity_kwh", "sqm", "use_category",
    "airTemperature", "relative_humidity",
    "windSpeed", "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "month_sin", "month_cos",
    "is_weekend"
]

parts = []

for file in sorted(source.rglob("*.parquet")):

    df = pd.read_parquet(file, columns=columns)

    valid = np.isfinite(df.electricity_kwh)
    df = df.loc[valid & (df.electricity_kwh >= 0)].copy()

    keys = df[["building_id", "timestamp"]].copy()
    keys["timestamp"] = pd.to_datetime(keys.timestamp).astype(f"datetime64[{args.timestamp_hash_unit}]")
    hashes = pd.util.hash_pandas_object(keys, index=False)

    df = df.loc[(hashes % 1000) < 20].copy()

    df["building_split"] = df.building_id.map(mapping)

    ts = pd.to_datetime(df.timestamp)

    df["temporal_split"] = np.select(
        [
            ts < pd.Timestamp("2016-11-01"),
            ts < pd.Timestamp("2017-01-01")
        ],
        ["train", "validation"],
        default="test"
    )

    parts.append(df)

sample = pd.concat(parts, ignore_index=True)

assert sample.building_split.notna().all()

sample.to_parquet(
    "results/pilot_dataset.parquet",
    index=False
)

print("\n--- PILOT DATASET ---")
print("Total sampled rows:", len(sample))

print("\n--- TEMPORAL SPLIT ---")
print(sample.temporal_split.value_counts())

print("\n--- CROSS-BUILDING SPLIT ---")
print(sample.building_split.value_counts())

print("\nSaved: results/pilot_dataset.parquet")
