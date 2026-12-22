"""Validation-only model selection and frozen independent test evaluation."""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["sqm", "airTemperature", "relative_humidity", "windSpeed",
           "hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos", "is_weekend"]
CATEGORICAL = ["use_category"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "electricity_kwh"
PROTOCOLS = ["temporal", "building"]
SEED = 42

# The original pilot settings plus predeclared, modest alternatives.
# Validation, never test, decides the winner.
GRIDS = {
    "lr": [{}],
    "rf": [
        {"n_estimators": 80, "max_depth": 16, "min_samples_leaf": 10, "max_features": 1.0},
        {"n_estimators": 80, "max_depth": 20, "min_samples_leaf": 5, "max_features": 0.7},
    ],
    "xgb": [
        {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.05},
        {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85},
    ],
    "lgbm": [
        {"n_estimators": 300, "num_leaves": 63, "learning_rate": 0.05},
        {"n_estimators": 500, "num_leaves": 127, "learning_rate": 0.04, "min_child_samples": 40},
    ],
    "catboost": [
        {"iterations": 300, "depth": 8, "learning_rate": 0.05},
        {"iterations": 650, "depth": 10, "learning_rate": 0.04, "l2_leaf_reg": 5},
    ],
}


def model_factory(name, params, threads=4):
    if name == "lr":
        estimator = LinearRegression()
    elif name == "rf":
        estimator = RandomForestRegressor(random_state=SEED, n_jobs=threads, **params)
    elif name == "xgb":
        from xgboost import XGBRegressor
        estimator = XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=threads, **params)
    elif name == "lgbm":
        from lightgbm import LGBMRegressor
        estimator = LGBMRegressor(random_state=SEED, n_jobs=threads, verbosity=-1, **params)
    elif name == "catboost":
        from catboost import CatBoostRegressor
        estimator = CatBoostRegressor(random_seed=SEED, thread_count=threads, verbose=False,
                                      allow_writing_files=False, **params)
    else:
        raise ValueError(f"Unknown model: {name}")
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if name == "lr":
        numeric_steps.append(("scaler", StandardScaler()))
    prep = ColumnTransformer([("numeric", Pipeline(numeric_steps), NUMERIC),
                              ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("preprocessing", prep), ("model", estimator)])


def metrics(actual, predicted, building_ids):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if len(actual) == 0 or len(actual) != len(predicted) or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Empty, inconsistent, or non-finite targets/predictions")
    err = np.abs(actual - predicted)
    positive = actual > 0
    macro = pd.DataFrame({"id": np.asarray(building_ids), "error": err}).groupby("id").error.mean()
    # Very small positive readings can make MAPE unstable. WAPE and MAE are primary.
    return {"rows": len(actual), "buildings": len(macro),
            "Macro_MAE": float(macro.mean()), "MAE": float(err.mean()),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.var(actual) > 0 else None,
            "WAPE": float(err.sum() / actual.sum() * 100) if actual.sum() > 0 else None,
            "MAPE_positive": float(np.mean(err[positive] / actual[positive]) * 100) if positive.any() else None,
            "MAPE_coverage_pct": float(positive.mean() * 100),
            "bias_kwh": float((predicted - actual).mean()),
            "median_absolute_error": float(np.median(err))}


def split_data(data, protocol):
    label = protocol + "_split"
    train = data[(data.hash_bucket < 20) & data[label].eq("train")]
    val = data[(data.hash_bucket < 20) & data[label].eq("validation")]
    test = data[data[label].eq("test")]
    assert len(train) and len(val) and len(test), f"Empty {protocol} partition"
    if protocol == "building":
        groups = [set(d.building_id) for d in (train, val, test)]
        assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i+1, 3))
    else:
        assert train.timestamp.max() < val.timestamp.min()
        assert val.timestamp.max() < test.timestamp.min()
    return train, val, test


def fit_predict(name, params, train, evaluate, threads):
    model = model_factory(name, params, threads)
    start = time.perf_counter()
    model.fit(train[FEATURES], train[TARGET])
    raw = model.predict(evaluate[FEATURES])
    predicted = np.maximum(raw, 0)
    score = metrics(evaluate[TARGET], predicted, evaluate.building_id)
    score["negative_predictions_before_clipping"] = int((raw < 0).sum())
    score["fit_predict_seconds"] = time.perf_counter() - start
    return model, predicted, score


def prediction_frame(data, pred):
    keep = ["timestamp", "building_id", "site_id", "use_category", "sqm", "electricity_kwh",
            "airTemperature", "long_zero_24h", "weather_available", "hash_bucket"]
    df = data[keep].copy()
    df["predicted_kwh"] = pred
    return df


def evaluate_protocol(data, out, protocol, models, threads, quick=False, sensitivity=True):
    train, val, test = split_data(data, protocol)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in models:
        candidates = GRIDS[name][:1] if quick else GRIDS[name]
        for j, params in enumerate(candidates):
            params = dict(params)
            if quick:
                if "n_estimators" in params: params["n_estimators"] = 5
                if "iterations" in params: params["iterations"] = 8
                if "max_depth" in params: params["max_depth"] = min(params["max_depth"], 4)
                if "depth" in params: params["depth"] = min(params["depth"], 4)
            print(f"{protocol}: validation {name}[{j}]", flush=True)
            _, _, score = fit_predict(name, params, train, val, threads)
            score.update(model=name, candidate=j, parameters=json.dumps(params, sort_keys=True),
                         protocol=protocol, train_rows=len(train))
            records.append(score)
            print(f"  Macro-MAE={score['Macro_MAE']:.4f}; R2={score['R2']}", flush=True)
    ranked = pd.DataFrame(records).sort_values(["Macro_MAE", "RMSE", "model", "candidate"])
    ranked.to_csv(out / "validation_ranking.csv", index=False)
    winner = ranked.iloc[0]
    choice = {"protocol": protocol, "model": winner.model, "parameters": json.loads(winner.parameters),
              "criterion": "lowest validation Macro-MAE, tie-break RMSE",
              "validation_macro_mae": float(winner.Macro_MAE), "test_rows": len(test),
              "quick_smoke_test": quick, "train_rows": len(train), "validation_rows": len(val)}
    # Freeze choice before any test predictions are generated.
    (out / "frozen_selection.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    development = pd.concat([train, val], ignore_index=True)
    test_scores = []
    comparisons = [("selected", choice["model"], choice["parameters"], development)]
    if choice["model"] != "lr":
        comparisons.append(("linear_baseline", "lr", {}, development))
    if sensitivity:
        no_long_zero = development[~development.long_zero_24h]
        if len(no_long_zero):
            comparisons.append(("exclude_long_zero_training", choice["model"], choice["parameters"], no_long_zero))
    for label, name, params, training in comparisons:
        print(f"{protocol}: final test {label}", flush=True)
        model, pred, score = fit_predict(name, params, training, test, threads)
        score.update(experiment=label, model=name, protocol=protocol, train_rows=len(training))
        test_scores.append(score)
        prediction_frame(test, pred).to_parquet(out / f"{label}_test_predictions.parquet", index=False)
        if label == "selected":
            joblib.dump(model, out / "selected_model.joblib", compress=3)
    pd.DataFrame(test_scores).to_csv(out / "test_metrics.csv", index=False)
    print(pd.DataFrame(test_scores).to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("results/final/final_sample.parquet"))
    p.add_argument("--out", type=Path, default=Path("results/final"))
    p.add_argument("--protocol", choices=PROTOCOLS, nargs="+", default=PROTOCOLS)
    p.add_argument("--models", nargs="+", choices=list(GRIDS), default=list(GRIDS))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--quick", action="store_true", help="Smoke testing only, not publishable research")
    p.add_argument("--no-sensitivity", action="store_true")
    args = p.parse_args()
    if args.quick and args.out == Path("results/final"):
        p.error("--quick requires a separate --out directory")
    data = pd.read_parquet(args.data)
    data.timestamp = pd.to_datetime(data.timestamp)
    assert not data.duplicated(["building_id", "timestamp"]).any()
    assert np.isfinite(data[TARGET]).all() and (data[TARGET] >= 0).all()
    for protocol in args.protocol:
        evaluate_protocol(data, args.out / protocol, protocol, args.models, args.threads,
                          args.quick, not args.no_sensitivity)


if __name__ == "__main__":
    main()
