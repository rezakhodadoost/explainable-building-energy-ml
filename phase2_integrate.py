import json
from pathlib import Path
import pandas as pd

root = Path("bdg2/data")
out = Path("results/integrated_bdg2")
temp = Path("results/integrated_bdg2.inprogress")

if out.exists() or temp.exists():
    raise RuntimeError(
        "Output directory already exists. Check previous results."
    )

metadata = pd.read_csv(
    root / "metadata/metadata.csv",
    usecols=[
        "building_id",
        "site_id",
        "primaryspaceusage",
        "sqm"
    ]
)

weather = pd.read_csv(
    root / "weather/weather.csv",
    parse_dates=["timestamp"]
)

assert metadata.building_id.is_unique
assert not weather.duplicated(
    ["site_id", "timestamp"]
).any()

temp.mkdir(parents=True)

total_rows = 0
observed_targets = 0
weather_matched = 0

reader = pd.read_csv(
    root / "meters/raw/electricity.csv",
    parse_dates=["timestamp"],
    chunksize=168
)

for i, chunk in enumerate(reader):

    long = chunk.melt(
        id_vars="timestamp",
        var_name="building_id",
        value_name="electricity_kwh"
    )

    merged = long.merge(
        metadata,
        on="building_id",
        how="left",
        validate="many_to_one"
    )

    assert merged.site_id.notna().all()
    assert len(merged) == len(long)

    merged = merged.merge(
        weather,
        on=["site_id", "timestamp"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    assert len(merged) == len(long)

    merged["weather_available"] = merged["_merge"].eq("both")
    merged = merged.drop(columns="_merge")

    total_rows += len(merged)
    observed_targets += int(merged.electricity_kwh.notna().sum())
    weather_matched += int(merged.weather_available.sum())

    for year, group in merged.groupby(merged.timestamp.dt.year):
        folder = temp / f"year={year}"
        folder.mkdir(parents=True, exist_ok=True)

        group.to_parquet(
            folder / f"part-{i:04d}.parquet",
            index=False,
            compression="snappy"
        )

    if i % 10 == 0:
        print(f"Chunk {i}: {total_rows:,} rows processed")

assert total_rows == 27684432
assert observed_targets == 26372337

temp.rename(out)

summary = {
    "total_rows": total_rows,
    "observed_targets": observed_targets,
    "missing_targets": total_rows - observed_targets,
    "weather_matched": weather_matched,
    "weather_unmatched": total_rows - weather_matched,
    "weather_match_pct": 100 * weather_matched / total_rows
}

Path("results/integration_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n--- INTEGRATION SUMMARY ---")
print(json.dumps(summary, indent=2))
print("\nSaved: results/integrated_bdg2")
