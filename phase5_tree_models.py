import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["rf", "xgb", "lgbm", "catboost"],
    required=True
)
args = parser.parse_args()

factories = {
    "rf": lambda: RandomForestRegressor(
        n_estimators=80,
        max_depth=16,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=4
    ),
    "xgb": lambda: XGBRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        tree_method="hist",
        random_state=42,
        n_jobs=4
    ),
    "lgbm": lambda: LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        random_state=42,
        n_jobs=4,
        verbosity=-1
    ),
    "catboost": lambda: CatBoostRegressor(
        iterations=300,
        depth=8,
        learning_rate=0.05,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False
    )
}

data = pd.read_parquet("results/pilot_dataset.parquet")

numeric = [
    "sqm", "airTemperature", "relative_humidity",
    "windSpeed", "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "month_sin", "month_cos", "is_weekend"
]

categorical = ["use_category"]
features = numeric + categorical
target = "electricity_kwh"

results = []
predictions = []

Path("results/models").mkdir(parents=True, exist_ok=True)

for protocol in ["temporal", "building"]:

    split = protocol + "_split"

    train = data[data[split] == "train"]
    val = data[data[split] == "validation"]

    X_train = train[features]
    y_train = train[target]

    X_val = val[features]
    y_val = val[target]

    preprocess = ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        )
    ])

    model = Pipeline([
        ("preprocessing", preprocess),
        ("model", factories[args.model]())
    ])

    print(f"\nTraining {args.model}: {protocol}...", flush=True)

    start = time.perf_counter()

    model.fit(X_train, y_train)
    pred = model.predict(X_val)

    elapsed = time.perf_counter() - start

    actual = y_val.to_numpy()
    positive = actual > 0

    result = {
        "model": args.model,
        "protocol": protocol,
        "train_rows": len(train),
        "validation_rows": len(val),
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "R2": r2_score(actual, pred),
        "MAPE_positive": np.mean(
            np.abs((actual[positive] - pred[positive])
                   / actual[positive])
        ) * 100,
        "MAPE_coverage_pct": positive.mean() * 100,
        "WAPE": np.abs(actual - pred).sum() / actual.sum() * 100,
        "negative_predictions": int((pred < 0).sum()),
        "fit_predict_seconds": elapsed
    }

    results.append(result)

    print(f"\n--- {protocol.upper()} VALIDATION ---")

    for key, value in result.items():
        print(f"{key}: {value}")

    frame = val[["timestamp", "building_id", target]].copy()
    frame["predicted_kwh"] = pred
    frame["protocol"] = protocol
    predictions.append(frame)

    joblib.dump(
        model,
        f"results/models/{args.model}_{protocol}.joblib"
    )

pd.DataFrame(results).to_csv(
    f"results/{args.model}_validation.csv",
    index=False
)

pd.concat(predictions, ignore_index=True).to_parquet(
    f"results/{args.model}_validation_predictions.parquet",
    index=False
)

print("\nModel validation completed.")
