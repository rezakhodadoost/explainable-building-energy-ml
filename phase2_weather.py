import pandas as pd

weather = pd.read_csv("bdg2/data/weather/weather.csv")
weather["timestamp"] = pd.to_datetime(weather["timestamp"])

print("\n--- WEATHER COLUMNS ---")
print(weather.columns.tolist())

print("\n--- WEATHER DATA SHAPE ---")
print(weather.shape)

print("\n--- MISSING VALUES ---")

quality = pd.DataFrame({
    "missing_count": weather.isna().sum(),
    "missing_pct": weather.isna().mean() * 100
})

print(quality.to_string())

quality.to_csv("results/weather_quality.csv")

print("\n--- WEATHER DESCRIPTIVE STATISTICS ---")
print(weather.describe().to_string())

print("\n--- WEATHER COVERAGE BY SITE ---")

expected = pd.date_range(
    "2016-01-01",
    "2017-12-31 23:00:00",
    freq="h"
)

coverage = []

for site, group in weather.groupby("site_id"):
    available = pd.DatetimeIndex(group.timestamp.unique())
    gaps = expected.difference(available)

    coverage.append({
        "site_id": site,
        "expected_hours": len(expected),
        "missing_hours": len(gaps),
        "coverage_pct": 100 * (1 - len(gaps) / len(expected))
    })

coverage = pd.DataFrame(coverage)
print(coverage.to_string(index=False))

coverage.to_csv("results/weather_site_coverage.csv", index=False)

print("\nSaved: weather_quality.csv")
print("Saved: weather_site_coverage.csv")
