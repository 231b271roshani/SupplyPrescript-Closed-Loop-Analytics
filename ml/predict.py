"""Load the trained model bundle and score shipments."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.data import FEATURES

LOW_RISK_THRESHOLD = 0.35
HIGH_RISK_THRESHOLD = 0.65


def load_bundle(path: Path) -> dict:
    """Load the dict bundle written by ``ml.train_model``; raise if missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model not found at {path}; train it with python -m ml.train_model")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "classifier" not in bundle or "regressor" not in bundle:
        raise ValueError(f"{path} is not a SupplyPrescript model bundle; retrain with python -m ml.train_model")
    return bundle


def _risk_level(probability: float) -> str:
    if probability < LOW_RISK_THRESHOLD:
        return "low"
    if probability < HIGH_RISK_THRESHOLD:
        return "medium"
    return "high"


def predict(bundle: dict, features: pd.DataFrame) -> list[dict]:
    """Score one or many feature rows (columns = ``FEATURES``)."""
    if len(features) == 0:
        return []
    columns = bundle.get("features", FEATURES)
    missing = [column for column in columns if column not in features.columns]
    if missing:
        raise ValueError(f"Feature frame is missing required columns: {', '.join(missing)}")
    frame = features[columns]
    probabilities = np.clip(bundle["classifier"].predict_proba(frame)[:, 1].astype(float), 0.0, 1.0)
    days = np.clip(bundle["regressor"].predict(frame).astype(float), 0.0, None)
    results = []
    for probability, delay_days in zip(probabilities, days):
        probability = float(probability)
        delay_days = float(delay_days)
        results.append(
            {
                "delay_probability": round(probability, 4),
                "is_delayed": bool(probability >= 0.5),
                "predicted_delay_days": round(delay_days, 2),
                "expected_delay_days": round(probability * delay_days, 2),
                "risk_level": _risk_level(probability),
            }
        )
    return results
