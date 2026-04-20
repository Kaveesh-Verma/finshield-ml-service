"""FastAPI entrypoint for the FinShield ML service."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import predict

app = FastAPI(title="FinShield ML", version="1.0.0")

# CORS — open by default; restrict in production to your Lovable domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class TxnIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    amount: float = Field(ge=0, le=10_000_000)
    merchant: str = Field(min_length=1, max_length=64)
    timestamp: str
    location: Optional[str] = "Unknown"
    device: Optional[str] = "Unknown"


class TxnOut(BaseModel):
    risk_score: int
    prediction: str
    confidence: float
    action: str
    reason: str
    top_factors: list[dict]
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}


@app.post("/predict", response_model=TxnOut)
def predict_endpoint(txn: TxnIn):
    try:
        return predict(txn.model_dump())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"prediction failed: {e}")
