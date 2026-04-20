# FinShield ML Fraud Detection Service

Production-grade fraud detection API using a hybrid ensemble:
- **Supervised**: Gradient Boosting Classifier (handles labeled fraud)
- **Anomaly**: Isolation Forest (catches unseen patterns)
- **Final score**: `0.7 * supervised + 0.3 * anomaly` → calibrated to 0–100

## Quick start

```bash
pip install -r requirements.txt
python ml/train.py        # generates model.pkl, scaler.pkl, encoder.pkl
uvicorn api.main:app --reload --port 8000
```

Test:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id":"U123","amount":5000,"merchant":"Zomato","timestamp":"2026-04-20T22:30:00","location":"Pune","device":"Android"}'
```

## Deploy to Render

1. Push this folder to a GitHub repo.
2. On [render.com](https://render.com) → **New Web Service** → connect repo.
3. Settings:
   - **Build**: `pip install -r requirements.txt && python ml/train.py`
   - **Start**: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
   - **Runtime**: Python 3.11
4. Copy the public URL (e.g. `https://finshield-ml.onrender.com`).
5. In your Lovable project, set the env var `VITE_ML_API_URL` to that URL.

## Deploy to Railway / Fly.io

Same idea — both auto-detect Python. Use the same start command.

## Architecture

```
/ml
  preprocess.py   # Feature engineering + scaler/encoder
  train.py        # Trains hybrid model on synthetic-but-realistic data
  model.pkl       # Saved bundle (created by train.py)

/api
  main.py         # FastAPI app
  inference.py    # Loads bundle, runs hybrid scoring, returns explainability
```

## Endpoints

- `GET /health` — liveness
- `POST /predict` — fraud scoring (see request/response below)

### Request
```json
{
  "user_id": "U123",
  "amount": 5000,
  "merchant": "Zomato",
  "timestamp": "2026-04-20T22:30:00",
  "location": "Pune",
  "device": "Android"
}
```

### Response
```json
{
  "risk_score": 78,
  "prediction": "fraud",
  "confidence": 0.89,
  "action": "otp",
  "reason": "Unusual hour + high amount + foreign merchant",
  "top_factors": [
    {"feature": "amount_zscore", "contribution": 0.34},
    {"feature": "hour_of_day",   "contribution": 0.21}
  ]
}
```

## Risk score → action

| Score   | Action |
|---------|--------|
| 0–40    | allow  |
| 41–70   | otp    |
| 71–100  | block  |

## Retraining

Replace `ml/train.py`'s `_synthesize_dataset()` with a loader for your real dataset (e.g. Kaggle Credit Card Fraud). Keep the feature schema identical and rerun `python ml/train.py`.
