import numpy as np
import pandas as pd
from pathlib import Path
import json

metadata = pd.read_csv("bdg2/data/metadata/metadata.csv")

electricity = pd.read_csv(
    "bdg2/data/meters/raw/electricity.csv",
    nrows=0
)

building_ids = sorted(set(electricity.columns) - {"timestamp"})

rng = np.random.default_rng(42)
ids = rng.permutation(building_ids)

n = len(ids)
n_train = int(n * 0.70)
n_val = int(n * 0.15)

train_ids = set(ids[:n_train])
val_ids = set(ids[n_train:n_train + n_val])
test_ids = set(ids[n_train + n_val:])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)
assert len(train_ids | val_ids | test_ids) == n

groups = {
    **dict.fromkeys(train_ids, "train"),
    **dict.fromkeys(val_ids, "validation"),
    **dict.fromkeys(test_ids, "test")
}

manifest = metadata[
    metadata.building_id.isin(building_ids)
][["building_id", "site_id", "primaryspaceusage"]].copy()

manifest["split"] = manifest.building_id.map(groups)

manifest.to_csv(
    "results/cross_building_split.csv",
    index=False
)

protocol = {
    "random_seed": 42,
    "temporal": {
        "train": "2016-01-01 to 2016-10-31",
        "validation": "2016-11-01 to 2016-12-31",
        "test": "2017-01-01 to 2017-12-31"
    },
    "cross_building": {
        "train_buildings": len(train_ids),
        "validation_buildings": len(val_ids),
        "test_buildings": len(test_ids),
        "overlap": 0
    }
}

Path("results/split_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

print("\n--- SPLIT PROTOCOL ---")
print(json.dumps(protocol, indent=2))

print("\n--- BUILDING COUNTS BY SPLIT AND USE ---")
print(pd.crosstab(
    manifest.primaryspaceusage.fillna("Unknown"),
    manifest.split
))

print("\nSaved: results/cross_building_split.csv")
print("Saved: results/split_protocol.json")
