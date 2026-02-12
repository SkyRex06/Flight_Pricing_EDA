from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data_Train.xlsx"
ARTIFACT_DIR = ROOT / "ml_model"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.joblib"


def duration_to_minutes(value: str | float | int | None) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan

    text = str(value).strip().lower()
    if not text:
        return np.nan

    hours = re.search(r"(\d+)\s*h", text)
    minutes = re.search(r"(\d+)\s*m", text)
    total = 0
    if hours:
        total += int(hours.group(1)) * 60
    if minutes:
        total += int(minutes.group(1))

    return float(total) if total > 0 else np.nan


def expand_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    transformed = df.copy()

    journey = pd.to_datetime(transformed["Date_of_Journey"], errors="coerce")
    transformed["Journey_Day"] = journey.dt.day
    transformed["Journey_Month"] = journey.dt.month
    transformed["Journey_Weekday"] = journey.dt.weekday

    dep = pd.to_datetime(transformed["Dep_Time"], format="%H:%M", errors="coerce")
    transformed["Dep_Hour"] = dep.dt.hour
    transformed["Dep_Minute"] = dep.dt.minute

    arr_raw = transformed["Arrival_Time"].astype(str).str.split(" ").str[0]
    arr = pd.to_datetime(arr_raw, format="%H:%M", errors="coerce")
    transformed["Arr_Hour"] = arr.dt.hour
    transformed["Arr_Minute"] = arr.dt.minute

    transformed["Duration_Minutes"] = transformed["Duration"].map(duration_to_minutes)

    transformed.drop(
        columns=["Date_of_Journey", "Dep_Time", "Arrival_Time", "Duration"],
        inplace=True,
        errors="ignore",
    )

    return transformed


def clean_total_stops(value: str | float | int | None) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip().lower()
    if not text:
        return "unknown"
    if text == "non-stop":
        return "0_stop"

    match = re.search(r"(\d+)", text)
    if match:
        return f"{match.group(1)}_stop"
    return text.replace(" ", "_")


def build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    working["Total_Stops"] = working["Total_Stops"].map(clean_total_stops)
    working = expand_datetime_features(working)
    return working


def train() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Training data not found at {DATA_PATH}")

    dataset = pd.read_excel(DATA_PATH)
    if "Price" not in dataset.columns:
        raise ValueError("Expected 'Price' column in Data_Train.xlsx")

    target = dataset["Price"]
    features = build_training_frame(dataset.drop(columns=["Price"]))

    categorical = [
        "Airline",
        "Source",
        "Destination",
        "Route",
        "Total_Stops",
        "Additional_Info",
    ]
    numeric = [col for col in features.columns if col not in categorical]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse=False),
                        ),
                    ]
                ),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median"))]
                ),
                numeric,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=250,
                    random_state=42,
                    max_depth=None,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    x_train, x_val, y_train, y_val = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model.fit(x_train, y_train)
    preds = model.predict(x_val)

    mae = float(mean_absolute_error(y_val, preds))
    r2 = float(r2_score(y_val, preds))

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(
        {
            "mae": mae,
            "r2": r2,
            "features": list(features.columns),
            "categorical": categorical,
            "numeric": numeric,
        },
        METADATA_PATH,
    )

    print(f"Saved model to {MODEL_PATH}")
    print(f"Validation MAE: {mae:.2f}")
    print(f"Validation R2 : {r2:.3f}")


if __name__ == "__main__":
    train()
