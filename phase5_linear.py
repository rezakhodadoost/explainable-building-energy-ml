import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

data = pd.read_parquet("results/pilot_dataset.parquet")

numeric = [
    "sqm",
    "airTemperature",
    "relative_humidity",
    "windSpeed",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos",
    "is_weekend"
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
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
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
        ("model", LinearRegression())
    ])

    start = time.perf_counter()

    model.fit(X_train, y_train)
    pred = model.predict(X_val)

    elapsed = time.perf_counter() - start

    positive = y_val.to_numpy() > 0

    mape = np.mean(
        np.abs(
            (y_val.to_numpy()[positive] - pred[positive])
            / y_val.to_numpy()[positive]
        )
    ) * 100

    wape = (
        np.abs(y_val.to_numpy() - pred).sum()
        / y_val.sum()
    ) * 100

    result = {
        "model": "Linear Regression",
        "protocol": protocol,
        "train_rows": len(train),
        "validation_rows": len(val),
        "MAE": mean_absolute_error(y_val, pred),
        "RMSE": np.sqrt(mean_squared_error(y_val, pred)),
        "R2": r2_score(y_val, pred),
        "MAPE_positive": mape,
        "MAPE_coverage_pct": positive.mean() * 100,
        "WAPE": wape,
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
        f"results/models/linear_regression_{protocol}.joblib"
    )

pd.DataFrame(results).to_csv(
    "results/linear_regression_validation.csv",
    index=False
)

pd.concat(predictions, ignore_index=True).to_parquet(
    "results/linear_regression_validation_predictions.parquet",
    index=False
)

print("\nLinear Regression validation completed.")
