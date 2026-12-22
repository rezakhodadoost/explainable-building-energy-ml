"""BDG2 provenance and non-destructive exploratory audit."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
BASE = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
PRIMARY = {"metadata.csv", "weather.csv", "electricity.csv"}

def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest() == item["sha256"]

def acquire(root, all_meters=False):
    for item in MANIFEST:
        path = root / item["path"]
        if not all_meters and path.name not in PRIMARY:
            continue
        if verify(path, item):
            print("Verified:", path)
            continue
        if path.exists():
            raise RuntimeError(f"Existing file differs from official manifest: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(BASE + item["path"], timeout=120) as response, tmp.open("wb") as f:
                while block := response.read(1024 * 1024):
                    f.write(block)
            if not verify(tmp, item):
                raise RuntimeError(f"Download failed integrity check: {path.name}")
            tmp.replace(path)
            print("Downloaded and verified:", path)
        finally:
            if tmp.exists():
                tmp.unlink()

def field_audit(df):
    return pd.DataFrame({"field": df.columns, "dtype": df.dtypes.astype(str).values,
                         "missing": df.isna().sum().values,
                         "missing_pct": df.isna().mean().values * 100,
                         "unique_nonnull": df.nunique().values})

def audit(root, out, enforce_manifest=True):
    out.mkdir(parents=True, exist_ok=True)
    if enforce_manifest:
        for item in MANIFEST:
            path = root / item["path"]
            if path.name in PRIMARY or path.exists():
                if not verify(path, item):
                    raise RuntimeError(f"Missing or altered official file: {path}")
    meta = pd.read_csv(root / "data/metadata/metadata.csv")
    weather = pd.read_csv(root / "data/weather/weather.csv")
    required = {"building_id", "site_id", "primaryspaceusage", "sqm"}
    if not required <= set(meta):
        raise ValueError(f"Missing metadata fields: {required - set(meta)}")
    if not {"site_id", "timestamp", "airTemperature", "dewTemperature"} <= set(weather):
        raise ValueError("Required weather fields missing")
    field_audit(meta).to_csv(out / "metadata_fields.csv", index=False)
    field_audit(weather).to_csv(out / "weather_fields.csv", index=False)
    uses = meta["primaryspaceusage"].fillna("Missing").value_counts()
    uses.rename_axis("use").rename("buildings").to_csv(out / "building_use_counts.csv")
    area = pd.to_numeric(meta.sqm, errors="coerce")
    weather_ts = pd.to_datetime(weather.timestamp, errors="coerce")
    report = {"source_verified": enforce_manifest, "metadata_rows": len(meta),
              "unique_buildings": int(meta.building_id.nunique()),
              "duplicate_building_ids": int(meta.building_id.duplicated().sum()),
              "missing_building_ids": int(meta.building_id.isna().sum()),
              "sites": int(meta.site_id.nunique()),
              "invalid_or_missing_area": int((area.isna() | (area <= 0)).sum()),
              "weather_rows": len(weather),
              "weather_invalid_timestamp": int(weather_ts.isna().sum()),
              "weather_duplicate_site_timestamp": int(weather.assign(timestamp=weather_ts).duplicated(["site_id","timestamp"]).sum()),
              "meters": {}}
    fig, ax = plt.subplots(figsize=(9, 6))
    uses.sort_values().plot.barh(ax=ax, color="#286477")
    ax.set_xlabel("Buildings"); ax.set_ylabel("Primary use")
    fig.tight_layout(); fig.savefig(out / "fig_building_use.png", dpi=300); plt.close(fig)
    for item in MANIFEST:
        path = root / item["path"]
        if "/meters/raw/" not in item["path"] or not path.exists():
            continue
        name = path.stem
        # Wide table avoids creating a large long table during exploratory QA.
        df = pd.read_csv(path, low_memory=False)
        ts = pd.to_datetime(df.pop("timestamp"), errors="coerce")
        numeric = df.apply(pd.to_numeric, errors="coerce")
        invalid_numeric = (df.notna() & numeric.isna()).sum()
        finite = numeric.replace([np.inf, -np.inf], np.nan)
        meter = pd.DataFrame({"building_id": finite.columns, "missing": df.isna().sum().values,
                              "invalid_numeric": invalid_numeric.values,
                              "nonfinite": np.isinf(numeric).sum().values,
                              "zero": finite.eq(0).sum().values, "negative": finite.lt(0).sum().values,
                              "observed_finite": finite.notna().sum().values,
                              "min": finite.min().values, "median": finite.median().values,
                              "p99": finite.quantile(.99).values, "max": finite.max().values})
        meter["missing_pct"] = 100 * meter.missing / len(df)
        meter.to_csv(out / f"{name}_building_qa.csv", index=False)
        report["meters"][name] = {"timestamps": len(ts), "buildings": len(df.columns),
             "start": str(ts.min()), "end": str(ts.max()),
             "invalid_timestamps": int(ts.isna().sum()), "duplicate_timestamps": int(ts.duplicated().sum()),
             "non_hourly_steps": int(ts.sort_values().diff().dropna().ne(pd.Timedelta(hours=1)).sum()),
             "unmatched_building_ids": sorted(set(df.columns) - set(meta.building_id.dropna())),
             "grid_cells": int(df.size), "missing": int(meter.missing.sum()),
             "invalid_numeric": int(meter.invalid_numeric.sum()), "infinite": int(meter.nonfinite.sum()),
             "zero": int(meter.zero.sum()), "negative": int(meter.negative.sum()),
             "observed_finite": int(meter.observed_finite.sum())}
        if name == "electricity":
            # Sample for illustration only, never for the QA counts.
            rng = np.random.default_rng(42)
            arr = finite.to_numpy(copy=False)
            n = min(200000, arr.size)
            idx = rng.choice(arr.size, size=n, replace=False)
            vals = arr[idx // arr.shape[1], idx % arr.shape[1]]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            fig, ax = plt.subplots(figsize=(8,5))
            ax.hist(np.log10(vals), bins=50, color="#286477")
            ax.set_xlabel("log10(positive hourly electricity [kWh])")
            ax.set_ylabel("Sampled observations")
            ax.set_title(f"Random cell sample (positive finite n={len(vals):,})")
            fig.tight_layout(); fig.savefig(out / "fig_electricity_distribution.png", dpi=300); plt.close(fig)
            report["electricity_histogram_positive_sample"] = len(vals)
            # Annual electricity intensity among complete, nonnegative years only.
            eui = []
            for year in sorted(ts.dropna().dt.year.unique()):
                mask = ts.dt.year.eq(year)
                expected = (pd.Timestamp(int(year)+1, 1, 1)-pd.Timestamp(int(year),1,1)) // pd.Timedelta(hours=1)
                v = finite.loc[mask]
                if len(v) != expected or ts[mask].duplicated().any() or ts[mask].min() != pd.Timestamp(int(year),1,1) or ts[mask].max() != pd.Timestamp(int(year),12,31,23):
                    continue
                valid = v.notna().all() & v.ge(0).all()
                totals = v.loc[:, valid].sum()
                eui.extend({"building_id": b, "year": int(year), "electricity_kwh": float(total)} for b,total in totals.items())
            eui = pd.DataFrame(eui, columns=["building_id","year","electricity_kwh"])
            lookup = meta[["building_id","sqm"]].copy()
            lookup["sqm"] = pd.to_numeric(lookup.sqm, errors="coerce")
            lookup = lookup[~lookup.building_id.duplicated(keep=False)]
            eui = eui.merge(lookup, on="building_id", how="left")
            eui = eui[eui.sqm.gt(0)].copy()
            eui["annual_electricity_intensity_kwh_m2"] = eui.electricity_kwh / eui.sqm
            eui.to_csv(out / "annual_electricity_intensity_complete_years.csv", index=False)
        del df, numeric, finite
    (out / "qa_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "bdg2")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--all-meters", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    if not a.audit_only:
        acquire(a.root, a.all_meters)
    audit(a.root, a.out)

if __name__ == "__main__":
    main()
