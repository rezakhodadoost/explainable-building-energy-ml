"""Reproduce the existing pilot efficiently and build an untouched larger holdout.

The original 2% hash-sampling design is retained; 10% of each held-out split is
retained for final evaluation. Raw readings are never overwritten.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from phase1 import MANIFEST, PRIMARY, verify


def zero_flags(values, minimum=24):
    """Mark each hour belonging to a contiguous zero run of length >= minimum."""
    mask = np.asarray(values) == 0
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    out = np.zeros(len(mask), dtype=bool)
    for start, end in zip(boundaries[::2], boundaries[1::2]):
        if end - start >= minimum:
            out[start:end] = True
    return out


def add_features(df):
    ts = df.timestamp
    df["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    df["day_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
    df["month_sin"] = np.sin(2 * np.pi * (ts.dt.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (ts.dt.month - 1) / 12)
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype("int8")
    t, td = df.airTemperature, df.dewTemperature
    valid = t.notna() & td.notna() & (td <= t)
    df["relative_humidity"] = (100 * np.exp(17.625 * td / (243.04 + td)
                                - 17.625 * t / (243.04 + t))).where(valid).clip(0, 100)
    df["use_category"] = df.primaryspaceusage.fillna("Unknown")
    df["sqm"] = df.sqm.where(df.sqm > 0)
    return df.drop(columns=["dewTemperature", "primaryspaceusage"])


def prepare(root, out, test_permille=100):
    if not 20 <= test_permille <= 1000:
        raise ValueError("test_permille must be between 20 and 1000")
    for item in MANIFEST:
        if Path(item["path"]).name in PRIMARY and not verify(root / item["path"], item):
            raise ValueError(f"Missing or unverified source: {item['path']}")
    wide = pd.read_csv(root / "data/meters/raw/electricity.csv", parse_dates=["timestamp"])
    meta = pd.read_csv(root / "data/metadata/metadata.csv",
                       usecols=["building_id", "site_id", "primaryspaceusage", "sqm"])
    weather = pd.read_csv(root / "data/weather/weather.csv", parse_dates=["timestamp"],
                          usecols=["site_id", "timestamp", "airTemperature", "dewTemperature", "windSpeed"])
    if wide.timestamp.isna().any() or wide.timestamp.duplicated().any():
        raise ValueError("Invalid electricity timestamps")
    if not wide.timestamp.is_monotonic_increasing or not wide.timestamp.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Zero-run analysis requires ordered continuous hourly timestamps")
    assert meta.building_id.is_unique
    assert not weather.duplicated(["site_id", "timestamp"]).any()
    ids = sorted(set(wide.columns) - {"timestamp"})
    assert set(ids) <= set(meta.building_id)
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(ids)
    n, ntrain, nval = len(ids), int(.7 * len(ids)), int(.15 * len(ids))
    mapping = {**dict.fromkeys(shuffled[:ntrain], "train"),
               **dict.fromkeys(shuffled[ntrain:ntrain+nval], "validation"),
               **dict.fromkeys(shuffled[ntrain+nval:], "test")}
    # Explicit resolution: pandas hashes native timestamp integers, and ns/us
    # gives different 2% samples despite identical wall-clock timestamps.
    # The archived final experiment used nanoseconds.
    ts = wide.timestamp.astype("datetime64[ns]")
    temporal = np.select([ts < pd.Timestamp("2016-11-01"),
                          ts < pd.Timestamp("2017-01-01")],
                         ["train", "validation"], default="test")
    out.mkdir(parents=True, exist_ok=True)
    split = meta[meta.building_id.isin(ids)][["building_id", "site_id", "primaryspaceusage"]].copy()
    split["split"] = split.building_id.map(mapping)
    split.to_csv(out / "cross_building_split.csv", index=False)
    parts = []
    observed, eligible, zero, longzero = 0, 0, 0, 0
    for i, building in enumerate(ids):
        values = wide[building].to_numpy(dtype=float)
        valid = np.isfinite(values) & (values >= 0)
        long = zero_flags(values)
        observed += int(np.isfinite(values).sum())
        eligible += int(valid.sum())
        zero += int((values == 0).sum())
        longzero += int(long.sum())
        keys = pd.DataFrame({"building_id": building, "timestamp": ts})
        hashmod = (pd.util.hash_pandas_object(keys, index=False).to_numpy() % 1000).astype("int16")
        keep = valid & (hashmod < test_permille) & ((hashmod < 20) | (temporal == "test") | (mapping[building] == "test"))
        part = keys.loc[keep].copy()
        part["electricity_kwh"] = values[keep]
        part["hash_bucket"] = hashmod[keep]
        part["long_zero_24h"] = long[keep]
        part["building_split"] = mapping[building]
        part["temporal_split"] = temporal[keep]
        parts.append(part)
        if i % 250 == 0:
            print(f"Sampled {i}/{n} buildings", flush=True)
    del wide
    data = pd.concat(parts, ignore_index=True)
    data = data.merge(meta, on="building_id", how="left", validate="many_to_one")
    assert data.site_id.notna().all()
    data = data.merge(weather, on=["site_id", "timestamp"], how="left", validate="many_to_one", indicator=True)
    data["weather_available"] = data.pop("_merge").eq("both")
    data = add_features(data)
    assert not data.duplicated(["building_id", "timestamp"]).any()
    assert data.building_split.notna().all()
    data.to_parquet(out / "final_sample.parquet", index=False)
    sample = data[data.hash_bucket < 20]
    summary = {"source_verified": True, "source_buildings": n, "source_hours": len(ts),
               "potential_cells": n * len(ts), "observed_finite": observed, "eligible_nonnegative": eligible,
               "zero_hours": zero, "long_zero_24h_hours": longzero,
               "training_validation_permille": 20, "test_permille": test_permille,
               "pilot_rows": len(sample), "sample_rows": len(data),
               "pilot_temporal": sample.temporal_split.value_counts().to_dict(),
               "pilot_building": sample.building_split.value_counts().to_dict(),
               "test_rows": {p: int((data[p + "_split"] == "test").sum()) for p in ("temporal", "building")},
               "weather_match_pct": float(data.weather_available.mean() * 100)}
    (out / "sample_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("bdg2"))
    p.add_argument("--out", type=Path, default=Path("results/final"))
    p.add_argument("--test-permille", type=int, default=100)
    a = p.parse_args()
    prepare(a.root, a.out, a.test_permille)
