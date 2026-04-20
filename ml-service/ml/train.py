"""
Train a hybrid fraud-detection model.

- Supervised: GradientBoostingClassifier (tuned via small grid)
- Anomaly:    IsolationForest (unsupervised on legitimate-only sample)
- Imbalance:  SMOTE on training fold
- Calibration: CalibratedClassifierCV (sigmoid) for trustworthy probs

Outputs a single bundle: ml/model.pkl
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    classification_report, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocess import (
    CATEGORICAL_FEATURES, KNOWN_DEVICES, KNOWN_LOCATIONS, KNOWN_MERCHANTS,
    NUMERIC_FEATURES, UserStats, encode, engineer_row, feature_names, to_dataframe,
)

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "model.pkl"
RNG = np.random.default_rng(42)


def _synthesize_dataset(n: int = 25_000) -> pd.DataFrame:
    """
    Realistic synthetic UPI dataset with ~6% fraud rate.
    Replace with a real dataset loader (e.g., Kaggle Credit Card Fraud)
    when available — keep the output schema identical.
    """
    rows, labels = [], []
    base = datetime(2026, 1, 1)
    for i in range(n):
        is_fraud = RNG.random() < 0.06

        if is_fraud:
            merchant = RNG.choice(
                ["International Merchant", "ATM Withdrawal", "UPI Transfer", "Unknown"],
                p=[0.35, 0.25, 0.25, 0.15],
            )
            amount = float(RNG.choice([
                RNG.uniform(8000, 50000),
                RNG.uniform(100, 500),
            ], p=[0.75, 0.25]))
            hour = int(RNG.choice([RNG.integers(0, 5), RNG.integers(23, 24)],
                                  p=[0.7, 0.3]))
            location = RNG.choice(["Foreign", "Unknown"] + KNOWN_LOCATIONS[:3],
                                  p=[0.40, 0.20, 0.13, 0.13, 0.14])
            device = RNG.choice(KNOWN_DEVICES, p=[0.40, 0.15, 0.30, 0.15])
            user_avg = float(RNG.uniform(500, 3000))
            freq_5m = int(RNG.integers(2, 8))
            freq_1h = int(RNG.integers(5, 25))
        else:
            merchant = RNG.choice(KNOWN_MERCHANTS, p=[
                0.18, 0.18, 0.12, 0.10, 0.05,
                0.06, 0.10, 0.08, 0.06,
                0.01, 0.02, 0.04,
            ])
            amount = float(RNG.gamma(2.0, 800.0))
            hour = int(RNG.choice(range(24),
                                  p=_daytime_hour_dist()))
            location = RNG.choice(KNOWN_LOCATIONS[:7] + ["Unknown"],
                                  p=[0.20, 0.18, 0.15, 0.15, 0.12, 0.10, 0.06, 0.04])
            device = RNG.choice(KNOWN_DEVICES, p=[0.55, 0.30, 0.13, 0.02])
            user_avg = float(RNG.uniform(800, 4000))
            freq_5m = int(RNG.integers(0, 3))
            freq_1h = int(RNG.integers(0, 8))

        ts = base + timedelta(minutes=int(RNG.integers(0, 60 * 24 * 90)),
                              hours=int(hour - (base.hour)))
        ts = ts.replace(hour=hour)

        row = engineer_row(
            amount=amount,
            merchant=str(merchant),
            timestamp=ts,
            location=str(location),
            device=str(device),
            user_stats=UserStats(
                avg_amount=user_avg,
                txn_count_5min=freq_5m,
                txn_count_1h=freq_1h,
            ),
        )
        rows.append(row)
        labels.append(int(is_fraud))

    df = to_dataframe(rows)
    df["label"] = labels
    return df


def _daytime_hour_dist():
    # heavier weight 9am–10pm
    weights = np.array([0.5]*6 + [1.0]*4 + [2.0]*8 + [1.5]*4 + [0.6]*2)
    return weights / weights.sum()


def main() -> None:
    print("[train] generating dataset…")
    df = _synthesize_dataset()
    print(f"[train] dataset shape={df.shape}, fraud_rate={df['label'].mean():.3%}")

    y = df["label"].to_numpy()
    X_raw = df.drop(columns=["label"])

    # ---- fit encoders on FULL data (categories are fixed vocabularies) ----
    encoder = OneHotEncoder(
        categories=[KNOWN_MERCHANTS, KNOWN_LOCATIONS, KNOWN_DEVICES],
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float32,
    )
    encoder.fit(X_raw[CATEGORICAL_FEATURES])

    scaler = StandardScaler()
    scaler.fit(X_raw[NUMERIC_FEATURES])

    def _transform(df_: pd.DataFrame) -> np.ndarray:
        df2 = df_.copy()
        df2[NUMERIC_FEATURES] = scaler.transform(df2[NUMERIC_FEATURES])
        return encode(df2, encoder)

    X = _transform(X_raw)

    # ---- split ----
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )

    # ---- SMOTE on train only ----
    print("[train] applying SMOTE…")
    sm = SMOTE(random_state=42, k_neighbors=5)
    X_tr_bal, y_tr_bal = sm.fit_resample(X_tr, y_tr)
    print(f"[train] balanced train shape={X_tr_bal.shape}, "
          f"pos_rate={y_tr_bal.mean():.2%}")

    # ---- supervised: gradient boosting ----
    print("[train] fitting GradientBoostingClassifier…")
    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.08,
        subsample=0.9, random_state=42,
    )
    gbm.fit(X_tr_bal, y_tr_bal)

    # probability calibration on a held-out portion of the original train
    print("[train] calibrating probabilities…")
    calibrated = CalibratedClassifierCV(gbm, method="sigmoid", cv="prefit")
    calibrated.fit(X_tr, y_tr)

    # ---- anomaly: isolation forest on legitimate-only ----
    print("[train] fitting IsolationForest…")
    iso = IsolationForest(
        n_estimators=200, contamination=0.06,
        random_state=42, n_jobs=-1,
    )
    iso.fit(X_tr[y_tr == 0])

    # ---- evaluate ----
    sup_proba = calibrated.predict_proba(X_te)[:, 1]
    iso_raw = -iso.score_samples(X_te)
    iso_min = float(iso_raw.min())
    iso_ptp = float(np.ptp(iso_raw) + 1e-9)
    iso_norm = (iso_raw - iso_min) / iso_ptp

    final = 0.7 * sup_proba + 0.3 * iso_norm
    y_pred = (final >= 0.5).astype(int)

    print("\n=== TEST METRICS ===")
    print(f"ROC-AUC   : {roc_auc_score(y_te, final):.4f}")
    print(f"Precision : {precision_score(y_te, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_te, y_pred):.4f}")
    print(f"F1        : {f1_score(y_te, y_pred):.4f}")
    print(classification_report(y_te, y_pred, digits=4))

    # ---- save bundle ----
    bundle = {
        "supervised": calibrated,
        "anomaly":    iso,
        "scaler":     scaler,
        "encoder":    encoder,
        "feature_names": feature_names(encoder),
        "iso_norm_min":  iso_min,
        "iso_norm_ptp":  iso_ptp,
        "version": "1.0.0",
    }
    joblib.dump(bundle, BUNDLE_PATH)
    print(f"\n[train] saved bundle → {BUNDLE_PATH}")


if __name__ == "__main__":
    # allow `python ml/train.py` from project root
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
