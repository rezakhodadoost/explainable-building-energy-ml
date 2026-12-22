import pandas as pd

metadata = pd.read_csv("bdg2/data/metadata/metadata.csv")
weather = pd.read_csv("bdg2/data/weather/weather.csv")
electricity = pd.read_csv(
    "bdg2/data/meters/raw/electricity.csv",
    nrows=0
)

building_ids = set(electricity.columns) - {"timestamp"}
metadata_ids = set(metadata["building_id"])

selected = metadata[
    metadata["building_id"].isin(building_ids)
]

print("\n--- INTEGRATION KEY VALIDATION ---")
print("Electricity buildings:", len(building_ids))
print("Matched buildings:", len(building_ids & metadata_ids))
print("Unmatched buildings:", len(building_ids - metadata_ids))

print("Metadata duplicate IDs:",
      metadata.building_id.duplicated().sum())

print("Missing site IDs:",
      selected.site_id.isna().sum())

print("Weather duplicate keys:",
      weather.duplicated(["site_id", "timestamp"]).sum())

print("Unmatched sites:",
      set(selected.site_id.dropna()) - set(weather.site_id))

print("\n--- ELECTRICITY BUILDINGS BY SITE ---")
print(selected.site_id.value_counts().to_string())

print("\n--- ELECTRICITY BUILDINGS BY USE ---")
print(
    selected.primaryspaceusage
    .fillna("Missing")
    .value_counts()
    .to_string()
)
