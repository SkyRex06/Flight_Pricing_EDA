from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml_model.train import build_training_frame

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "ml_model" / "model.joblib"
METADATA_PATH = ROOT / "ml_model" / "model_metadata.joblib"

app = FastAPI(title="Flight Fare Predictor API", version="1.0.0")


class FlightFeatures(BaseModel):
    Airline: str = Field(..., example="IndiGo")
    Date_of_Journey: str = Field(..., example="24/03/2019")
    Source: str = Field(..., example="Delhi")
    Destination: str = Field(..., example="Cochin")
    Route: str = Field(..., example="DEL → BLR → COK")
    Dep_Time: str = Field(..., example="22:20")
    Arrival_Time: str = Field(..., example="01:10")
    Duration: str = Field(..., example="2h 50m")
    Total_Stops: str = Field(..., example="1 stop")
    Additional_Info: str = Field(..., example="No info")


@lru_cache
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model artifact missing. Run `python ml_model/train.py` before starting the API."
        )
    return joblib.load(MODEL_PATH)


@lru_cache
def load_metadata():
    if METADATA_PATH.exists():
        return joblib.load(METADATA_PATH)
    return {}


@app.get("/api/health")
def health():
    metadata = load_metadata()
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "metrics": {
            "mae": metadata.get("mae"),
            "r2": metadata.get("r2"),
        },
    }


@app.post("/api/predict")
def predict(payload: FlightFeatures):
    try:
        model = load_model()
        raw_df = pd.DataFrame([payload.model_dump()])
        transformed = build_training_frame(raw_df)
        prediction = float(model.predict(transformed)[0])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    return {
        "predicted_price_inr": round(prediction, 2),
        "currency": "INR",
    }
