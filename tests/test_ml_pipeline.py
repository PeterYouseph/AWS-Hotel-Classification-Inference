"""Unit tests for feature engineering, train-serve parity, and multi-model training."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.dataset import generate_synthetic_hotel_dataset
from src.ml.features import add_domain_features, assign_price_tier
from src.ml.train import train_and_evaluate


def test_price_tier_threshold_mapping():
    prices = pd.Series([50.0, 85.0, 85.01, 114.99, 115.0, 220.0])
    tiers = assign_price_tier(prices).tolist()
    assert tiers == [0, 0, 1, 1, 2, 2]


def test_domain_feature_engineering_handles_zero_nights():
    df = pd.DataFrame(
        [
            {
                "no_of_adults": 2,
                "no_of_children": 1,
                "no_of_weekend_nights": 0,
                "no_of_week_nights": 0,
                "arrival_month": 6,
            }
        ]
    )
    out = add_domain_features(df)
    assert out.loc[0, "total_guests"] == 3
    assert out.loc[0, "total_nights"] == 0
    assert out.loc[0, "weekend_ratio"] == 0.0
    assert np.isfinite(out.loc[0, "arrival_month_sin"])


def test_training_pipeline_preserves_scaler_for_single_row_inference(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    report = train_and_evaluate(
        synthetic_rows=1200,
        model_out=model_path,
        metrics_out=metrics_path,
    )
    assert model_path.exists()
    assert metrics_path.exists()
    assert len(report["benchmarks"]) == 4
    assert report["selected_metrics"]["accuracy"] > 0.72
    assert report["selected_metrics"]["roc_auc_ovr"] > 0.85

    # Verify fitted preprocessor does NOT zero out single-row numeric inputs (regression test)
    import joblib

    artifact = joblib.load(model_path)
    pipe = artifact["pipeline"]
    X_sample, _ = generate_synthetic_hotel_dataset(n_samples=2, seed=99)
    row_a = X_sample.iloc[[0]]
    row_b = X_sample.iloc[[1]]
    transformed_a = pipe[:-1].transform(row_a)
    transformed_b = pipe[:-1].transform(row_b)
    assert not np.allclose(transformed_a, 0.0)
    assert not np.allclose(transformed_a, transformed_b)
