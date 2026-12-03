"""Train and evaluate the shipment delay models.

Two XGBoost models are trained and saved together as a dict bundle:

* ``classifier`` -- P(shipment is delayed)
* ``regressor``  -- days late *given* a delay (trained on delayed rows only)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

from ml.data import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    generate_sample_data,
    load_and_prepare_data,
)

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "delay_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
RANDOM_STATE = 42
DAYS_TARGET = "days_late"


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numbers", "passthrough", NUMERIC_FEATURES),
        ]
    )


def _build_classifier() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=200,
                    max_depth=2,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _build_regressor() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", _preprocessor()),
            (
                "regressor",
                XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=150,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _prepare_extra(extra_data: pd.DataFrame | None) -> pd.DataFrame:
    columns = FEATURES + [DAYS_TARGET, TARGET]
    if extra_data is None or len(extra_data) == 0:
        return pd.DataFrame(columns=columns)
    missing = sorted(set(columns) - set(extra_data.columns))
    if missing:
        raise ValueError(f"extra_data is missing required columns: {', '.join(missing)}")
    extra = extra_data[columns].copy().dropna()
    extra[DAYS_TARGET] = pd.to_numeric(extra[DAYS_TARGET], errors="coerce").clip(lower=0)
    extra = extra.dropna(subset=[DAYS_TARGET])
    extra[TARGET] = (extra[DAYS_TARGET] > 0).astype(int)
    for column in NUMERIC_FEATURES:
        extra[column] = pd.to_numeric(extra[column], errors="coerce")
    return extra.dropna().reset_index(drop=True)


def train_model(
    data_path: Path = DATA_PATH,
    artifact_dir: Path = ARTIFACT_DIR,
    extra_data: pd.DataFrame | None = None,
    trigger: str = "manual",
) -> dict:
    data_path = Path(data_path)
    artifact_dir = Path(artifact_dir)
    if not data_path.exists():
        generate_sample_data(data_path)
    data = load_and_prepare_data(data_path)
    train, test = train_test_split(
        data,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=data[TARGET],
    )
    extra = _prepare_extra(extra_data)
    if len(extra):
        train = pd.concat([train[FEATURES + [DAYS_TARGET, TARGET]], extra], ignore_index=True)
    for column in NUMERIC_FEATURES:
        train[column] = train[column].astype(float)

    classifier = _build_classifier()
    classifier.fit(train[FEATURES], train[TARGET].astype(int))
    predictions = classifier.predict(test[FEATURES])
    probabilities = classifier.predict_proba(test[FEATURES])[:, 1]

    delayed_train = train[train[TARGET] == 1]
    regressor = _build_regressor()
    regressor.fit(delayed_train[FEATURES], delayed_train[DAYS_TARGET].astype(float))
    delayed_test = test[test[TARGET] == 1]
    if len(delayed_test):
        predicted_days = np.clip(regressor.predict(delayed_test[FEATURES]), 0, None)
        mae_days = float(mean_absolute_error(delayed_test[DAYS_TARGET], predicted_days))
    else:  # pragma: no cover - stratified split guarantees delayed test rows
        mae_days = 0.0

    delayed_total = int(data[TARGET].sum()) + int(extra[TARGET].astype(int).sum())
    trained_at = datetime.now(timezone.utc)
    version = "v" + trained_at.strftime("%Y%m%d-%H%M%S-%f")
    metrics = {
        "model": "XGBoostClassifier",
        "regressor": "XGBoostRegressor",
        "version": version,
        "trigger": trigger,
        "trained_at": trained_at.isoformat(),
        "random_state": RANDOM_STATE,
        "rows": len(data) + len(extra),
        "train_rows": len(train),
        "test_rows": len(test),
        "feedback_rows": len(extra),
        "delayed_shipments": delayed_total,
        "delay_rate": round(delayed_total / (len(data) + len(extra)), 4),
        "accuracy": round(float(accuracy_score(test[TARGET], predictions)), 4),
        "precision": round(float(precision_score(test[TARGET], predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(test[TARGET], predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(test[TARGET], predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(test[TARGET], probabilities)), 4),
        "mae_days": round(mae_days, 4),
    }
    bundle = {
        "classifier": classifier,
        "regressor": regressor,
        "features": list(FEATURES),
        "version": version,
        "metrics": metrics,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_dir / MODEL_PATH.name)
    (artifact_dir / METRICS_PATH.name).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train the shipment delay models and write the bundle + metrics.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="shipment CSV (generated if missing)")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR, help="output directory for model + metrics")
    parser.add_argument("--trigger", default="manual", help="label recorded in the metrics' trigger field")
    args = parser.parse_args(argv)
    metrics = train_model(args.data, args.artifacts, trigger=args.trigger)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
