# Flight Fare Prediction (EDA → ML → Backend + Frontend)

This repository now includes a complete path from exploratory analysis data to a deployable ML app:

- **EDA source**: `Flight.ipynb`
- **Training data**: `Data_Train.xlsx`
- **Model training pipeline**: `ml_model/train.py`
- **Prediction API (FastAPI)**: `api/index.py`
- **Frontend (HTML + JS)**: `index.html`
- **Vercel deployment config**: `vercel.json`

## 1) What this app does

You can train a flight price prediction model and serve it via a backend endpoint. A frontend form sends flight details to the API and displays the predicted fare.

## 2) Local setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3) Train the model

```bash
python ml_model/train.py
```

Artifacts are saved to:

- `ml_model/model.joblib`
- `ml_model/model_metadata.joblib`

## 4) Run backend locally

```bash
uvicorn api.index:app --reload --port 8000
```

Endpoints:

- `GET /api/health`
- `POST /api/predict`

Example prediction request:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Airline": "IndiGo",
    "Date_of_Journey": "24/03/2019",
    "Source": "Delhi",
    "Destination": "Cochin",
    "Route": "DEL → BOM → COK",
    "Dep_Time": "22:20",
    "Arrival_Time": "01:10",
    "Duration": "2h 50m",
    "Total_Stops": "1 stop",
    "Additional_Info": "No info"
  }'
```

## 5) Frontend

Open `index.html` with any static server, or deploy via Vercel with the provided `vercel.json`.

The frontend submits to `/api/predict` and renders the returned INR estimate.

## 6) Deploy on Vercel

1. Push this repo to GitHub.
2. Import the repository in Vercel.
3. Vercel uses:
   - `api/index.py` as a Python Serverless Function
   - `index.html` as static frontend
4. Ensure model artifacts are built and available in deployment (recommended: run training in CI and commit artifacts, or add a build step).

## 7) Notes for production

- Add request validation rules for date/time formats.
- Replace/upgrade the model after cross-validation and feature optimization.
- Add auth/rate-limits if exposing the API publicly.
- Add monitoring and model versioning.
