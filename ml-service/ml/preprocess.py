"""
Feature engineering pipeline for fraud detection.

Keeps train-time and inference-time logic in ONE place so features stay
consistent. The same `build_features(df)` is used by train.py and the
FastAPI /predict handler.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

# Categorical vocabularies — extend as you onboard real merchants/devices/cities.
KNOWN_MERCHANTS = [
    "Zomato", "Swiggy", "Amazon India", "Flipkart", "BookMyShow",
    "IRCTC", "Jio Recharge", "UPI Transfer", "Uber",
    "International Merchant", "ATM Withdrawal", "Unknown",
]
KNOWN_DEVICES  = ["Android", "iOS", "Web", "Unknown"]
KNOWN_LOCATIONS = [
    "Pune", "Mumbai", "Delhi", "Bangalore", "Hyderabad",
    "Chennai", "Kolkata", "Foreign", "Unknown",
]

# Historical fraud rate per merchant (illustrative; in production, compute
# this from your fraud_logs table and refresh on each retraining run).
MERCHANT_RISK = {
    "International Merchant": 0.42,
    "ATM Withdrawal":         0.18,
    "UPI Transfer":           0.12,
    "Amazon India":           0.04,
    "Flipkart":               0.04,
    "BookMyShow":             0.03,
    "Uber":                   0.03,
    "Zomato":                 0.02,
    "Swiggy":                 0.02,
    "IRCTC":                  0.05,
    "Jio Recharge":           0.02,
    "Unknown":                0.20,
}

NUMERIC_FEATURES = [
    "amount",
    "amount_log",
    "hour_of_day",
    "is_night",
    "is_weekend",
    "merchant_risk",
    "amount_zscore",          # vs user's recent average
    "txn_freq_5min",          # rolling count
    "txn_freq_1h",
    "deviation_from_avg",     # |amount - user_avg| / (user_avg + 1)
]

CATEGORICAL_FEATURES = ["merchant", "location", "device"]

ALL_FEATURE_NAMES: list[str] = []  # populated after one-hot expansion


@dataclass
class UserStats:
    """Per-user rolling stats. In production, back this with Redis/Postgres."""
    avg_amount: float = 1500.0
    txn_count_5min: int = 0
    txn_count_1h: int = 0


def _safe_merchant(name: str) -> str:
    return name if name in KNOWN_MERCHANTS else "Unknown"

def _safe_device(name: str) -> str:
    return name if name in KNOWN_DEVICES else "Unknown"

def _safe_location(name: str) -> str:
    return name if name in KNOWN_LOCATIONS else "Unknown"


def engineer_row(
    *,
    amount: float,
    merchant: str,
    timestamp: datetime,
    location: str,
    device: str,
    user_stats: UserStats,
) -> dict:
    """Build a single feature dict — used at inference time."""
    merchant = _safe_merchant(merchant)
    location = _safe_location(location)
    device   = _safe_device(device)

    hour       = timestamp.hour
    is_night   = int(hour < 6 or hour > 22)
    is_weekend = int(timestamp.weekday() >= 5)

    avg = max(user_stats.avg_amount, 1.0)
    deviation = abs(amount - avg) / (avg + 1.0)
    zscore    = (amount - avg) / (avg * 0.5 + 1.0)  # cheap robust z

    return {
        "amount":              float(amount),
        "amount_log":          float(np.log1p(amount)),
        "hour_of_day":         float(hour),
        "is_night":            float(is_night),
        "is_weekend":          float(is_weekend),
        "merchant_risk":       float(MERCHANT_RISK.get(merchant, 0.10)),
        "amount_zscore":       float(zscore),
        "txn_freq_5min":       float(user_stats.txn_count_5min),
        "txn_freq_1h":         float(user_stats.txn_count_1h),
        "deviation_from_avg":  float(deviation),
        "merchant":            merchant,
        "location":            location,
        "device":              device,
    }


def to_dataframe(rows: Iterable[dict]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    # ensure dtypes
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str).fillna("Unknown")
    return df


def encode(df: pd.DataFrame, encoder) -> np.ndarray:
    """One-hot encode categoricals + concat with numeric block."""
    cats = encoder.transform(df[CATEGORICAL_FEATURES])
    nums = df[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    return np.hstack([nums, cats]).astype(np.float32)


def feature_names(encoder) -> list[str]:
    cat_names = list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return NUMERIC_FEATURES + cat_names
