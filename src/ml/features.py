"""Shared training/serving feature engineering pipeline (prevents train-serve skew)."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import BOOKING_STATUSES, MARKET_SEGMENTS, MEAL_PLANS, ROOM_TYPES

RAW_NUMERIC_COLUMNS = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "required_car_parking_space",
    "lead_time",
    "arrival_year",
    "arrival_month",
    "arrival_date",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "no_of_special_requests",
]

CATEGORICAL_COLUMNS = [
    "type_of_meal_plan",
    "room_type_reserved",
    "market_segment_type",
    "booking_status",
]

ENGINEERED_NUMERIC_COLUMNS = [
    *RAW_NUMERIC_COLUMNS,
    "total_guests",
    "total_nights",
    "weekend_ratio",
    "arrival_month_sin",
    "arrival_month_cos",
]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministically derive stay, occupancy, and cyclical seasonality features."""
    out = df.copy()
    out["total_guests"] = out["no_of_adults"] + out["no_of_children"]
    out["total_nights"] = out["no_of_weekend_nights"] + out["no_of_week_nights"]
    denom = np.maximum(out["total_nights"].to_numpy(dtype=float), 1.0)
    out["weekend_ratio"] = out["no_of_weekend_nights"].to_numpy(dtype=float) / denom
    angle = 2.0 * np.pi * out["arrival_month"].to_numpy(dtype=float) / 12.0
    out["arrival_month_sin"] = np.sin(angle)
    out["arrival_month_cos"] = np.cos(angle)
    return out


def assign_price_tier(avg_price_per_room: pd.Series) -> pd.Series:
    """Map continuous room price (€) to 0-indexed classes {0: Economy, 1: Mid-Range, 2: Premium}."""
    prices = pd.to_numeric(avg_price_per_room, errors="coerce")
    return pd.Series(
        np.select([prices <= 85.0, prices < 115.0], [0, 1], default=2),
        index=avg_price_per_room.index,
        dtype=int,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build a stateful preprocessing pipeline fitted strictly on training data."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ENGINEERED_NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(
                    categories=[
                        list(MEAL_PLANS),
                        list(ROOM_TYPES),
                        list(MARKET_SEGMENTS),
                        list(BOOKING_STATUSES),
                    ],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
    )


def make_feature_step() -> FunctionTransformer:
    return FunctionTransformer(add_domain_features, validate=False)
