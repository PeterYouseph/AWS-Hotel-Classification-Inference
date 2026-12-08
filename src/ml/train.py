"""Reproducible multi-model training, stratified evaluation, and artifact export CLI."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import get_settings
from src.ml.dataset import generate_synthetic_hotel_dataset, load_kaggle_csv
from src.ml.features import build_preprocessor, make_feature_step


def _candidate_estimators() -> dict[str, Any]:
    return {
        "Dummy (Stratified Baseline)": DummyClassifier(strategy="stratified", random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=600, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def train_and_evaluate(
    *,
    data_path: Path | None = None,
    synthetic_rows: int = 6000,
    model_out: Path | None = None,
    metrics_out: Path | None = None,
) -> dict[str, Any]:
    """Train 4 classifiers, benchmark on stratified test split, and persist winning pipeline."""
    settings = get_settings()
    model_path = Path(model_out or settings.model_artifact_path)
    metrics_path = Path(metrics_out or settings.metrics_artifact_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if data_path is not None:
        X, y = load_kaggle_csv(data_path)
        data_source = str(data_path)
    else:
        X, y = generate_synthetic_hotel_dataset(n_samples=synthetic_rows, seed=42)
        data_source = f"synthetic_calibrated ({synthetic_rows} rows)"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    benchmarks: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    best_confusion: dict[str, list[list[int]]] = {}

    for name, estimator in _candidate_estimators().items():
        pipe = Pipeline(
            steps=[
                ("features", make_feature_step()),
                ("preprocess", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)

        metrics = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
            "precision_weighted": round(
                float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
            "recall_weighted": round(
                float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
            "roc_auc_ovr": round(
                float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")), 4
            ),
        }
        benchmarks.append(metrics)
        fitted_pipelines[name] = pipe
        best_confusion[name] = confusion_matrix(y_test, y_pred).tolist()

    benchmarks.sort(key=lambda row: (row["macro_f1"], row["accuracy"]), reverse=True)
    best_name = benchmarks[0]["model"]
    best_pipeline = fitted_pipelines[best_name]

    artifact = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "data_source": data_source,
        "class_mapping": {0: 1, 1: 2, 2: 3},
    }
    joblib.dump(artifact, model_path)

    report = {
        "trained_at_utc": artifact["trained_at_utc"],
        "data_source": data_source,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_name,
        "selected_metrics": benchmarks[0],
        "confusion_matrix": best_confusion[best_name],
        "benchmarks": benchmarks,
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark hotel price-tier classifiers.")
    parser.add_argument("--data-path", type=Path, default=None, help="Path to Kaggle Hotel Reservations CSV.")
    parser.add_argument("--synthetic-rows", type=int, default=6000, help="Synthetic sample size when --data-path is omitted.")
    args = parser.parse_args()

    report = train_and_evaluate(data_path=args.data_path, synthetic_rows=args.synthetic_rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
