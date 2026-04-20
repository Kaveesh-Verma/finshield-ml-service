"""
Inference: load the model bundle once, expose `predict(payload) -> dict`.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Make `ml/` importable regardless of cwd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))

from preprocess import (  # noqa: E402
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, UserStats, encode, engineer_row, to_dataframe,
)

BUNDLE_PATH = ROOT / "ml" / "model.pkl"

_bundle: dict[str, Any] | None = None
# Per-user rolling stats (in-process; swap for Redis in production)
_user_state: dict[str, UserStats] = {}


def _load() -> dict[str, Any]:
    global _bundle
    if _bundle is None:
        if not BUNDLE_PATH.exists():
            raise RuntimeError(
                f"model bundle not found at {BUNDLE_PATH}. "
                "Run `python ml/train.py` first."
            )
        _bundle = joblib.load(BUNDLE_PATH)
    return _bundle


def _update_user_stats(user_id: str, amount: float) -> UserStats:
    s = _user_state.get(user_id) or UserStats()
    # cheap exponential moving average + freq increment
    s.avg_amount = 0.9 * s.avg_amount + 0.1 * amount
    s.txn_count_5min += 1
    s.txn_count_1h += 1
    _user_state[user_id] = s
    return s


def _action_for(score: int) -> str:
    if score <= 40: return "allow"
    if score <= 70: return "otp"
    return "block"


def _top_factors(model, x_row: np.ndarray, names: list[str], k: int = 3):
    """Approximate per-prediction contributions using global feature importance × |scaled value|."""
    try:
        # CalibratedClassifierCV wraps the base estimator
        base = model.calibrated_classifiers_[0].estimator
        importances = base.feature_importances_
    except Exception:
        return []
    contrib = importances * np.abs(x_row)
    idx = np.argsort(contrib)[::-1][:k]
    total = contrib.sum() + 1e-9
    return [
        {"feature": names[i], "contribution": float(contrib[i] / total)}
        for i in idx
    ]


def _reason_from_factors(factors: list[dict]) -> str:
    if not factors:
        return "Combined risk signals"
    pretty = {
        "amount":             "high amount",
        "amount_log":         "high amount",
        "amount_zscore":      "amount unusual for user",
        "deviation_from_avg": "unusual spending pattern",
        "hour_of_day":        "unusual hour",
        "is_night":           "night-time transaction",
        "is_weekend":         "weekend activity",
        "merchant_risk":      "high-risk merchant",
        "txn_freq_5min":      "burst of transactions",
        "txn_freq_1h":        "elevated activity",
    }
    parts = []
    for f in factors:
        name = f["feature"].split("_")[0] if f["feature"].startswith(("merchant_", "location_", "device_")) else f["feature"]
        if f["feature"].startswith("merchant_"):
            parts.append(f"merchant: {f['feature'].removeprefix('merchant_')}")
        elif f["feature"].startswith("location_"):
            parts.append(f"location: {f['feature'].removeprefix('location_')}")
        elif f["feature"].startswith("device_"):
            parts.append(f"device: {f['feature'].removeprefix('device_')}")
        else:
            parts.append(pretty.get(f["feature"], f["feature"]))
    return " + ".join(parts[:3])


def predict(payload: dict) -> dict:
    bundle = _load()
    sup = bundle["supervised"]
    iso = bundle["anomaly"]
    scaler = bundle["scaler"]
    encoder = bundle["encoder"]
    names = bundle["feature_names"]

    user_id = payload["user_id"]
    amount = float(payload["amount"])
    ts = datetime.fromisoformat(payload["timestamp"].replace("Z", "+00:00")) \
        if isinstance(payload["timestamp"], str) else payload["timestamp"]

    stats = _update_user_stats(user_id, amount)

    row = engineer_row(
        amount=amount,
        merchant=payload.get("merchant", "Unknown"),
        timestamp=ts,
        location=payload.get("location", "Unknown"),
        device=payload.get("device", "Unknown"),
        user_stats=stats,
    )
    df = to_dataframe([row])
    df[NUMERIC_FEATURES] = scaler.transform(df[NUMERIC_FEATURES])
    X = encode(df, encoder)

    sup_proba = float(sup.predict_proba(X)[0, 1])
    iso_raw = float(-iso.score_samples(X)[0])
    iso_norm = (iso_raw - bundle["iso_norm_min"]) / bundle["iso_norm_ptp"]
    iso_norm = float(np.clip(iso_norm, 0.0, 1.0))

    final = 0.7 * sup_proba + 0.3 * iso_norm
    score = int(round(final * 100))
    score = max(0, min(100, score))
    action = _action_for(score)
    factors = _top_factors(sup, X[0], names, k=3)

    return {
        "risk_score": score,
        "prediction": "fraud" if score >= 50 else "legit",
        "confidence": round(sup_proba if score >= 50 else 1 - sup_proba, 4),
        "action": action,
        "reason": _reason_from_factors(factors),
        "top_factors": factors,
        "model_version": bundle.get("version", "1.0.0"),
    }
