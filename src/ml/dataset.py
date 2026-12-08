"""Dataset loading for Kaggle Hotel Reservations CSV or calibrated synthetic fallback."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BOOKING_STATUSES, MARKET_SEGMENTS, MEAL_PLANS, ROOM_TYPES
from src.ml.features import assign_price_tier


def load_kaggle_csv(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the Kaggle Hotel Reservations CSV and derive 3-tier price targets."""
    df = pd.read_csv(csv_path)
    if "label_avg_price_per_room" in df.columns:
        y = df["label_avg_price_per_room"].astype(int)
        if y.min() == 1:
            y = y - 1
    elif "avg_price_per_room" in df.columns:
        y = assign_price_tier(df["avg_price_per_room"])
    else:
        raise ValueError("CSV must contain 'avg_price_per_room' or 'label_avg_price_per_room'.")

    drop_cols = [c for c in ("Booking_ID", "avg_price_per_room", "label_avg_price_per_room") if c in df.columns]
    X = df.drop(columns=drop_cols)
    return X, y


def generate_synthetic_hotel_dataset(n_samples: int = 6000, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a realistic, reproducible hotel reservation dataset matching Kaggle's schema.

    Allows full training, benchmarking, Docker builds, and CI verification without external downloads.
    """
    rng = np.random.default_rng(seed)

    no_of_adults = rng.choice([1, 2, 3], size=n_samples, p=[0.22, 0.66, 0.12])
    no_of_children = rng.choice([0, 1, 2], size=n_samples, p=[0.82, 0.12, 0.06])
    no_of_weekend_nights = rng.integers(0, 4, size=n_samples)
    no_of_week_nights = rng.integers(0, 6, size=n_samples)
    meal_plan = rng.choice(MEAL_PLANS, size=n_samples, p=[0.72, 0.12, 0.02, 0.14])
    parking = rng.choice([0, 1], size=n_samples, p=[0.95, 0.05])
    room_type = rng.choice(ROOM_TYPES, size=n_samples, p=[0.70, 0.04, 0.01, 0.16, 0.03, 0.04, 0.02])
    lead_time = rng.exponential(scale=75.0, size=n_samples).clip(0, 420).astype(int)
    arrival_year = rng.choice([2023, 2024, 2025], size=n_samples, p=[0.25, 0.40, 0.35])
    arrival_month = rng.integers(1, 13, size=n_samples)
    arrival_date = rng.integers(1, 29, size=n_samples)
    market_segment = rng.choice(MARKET_SEGMENTS, size=n_samples, p=[0.01, 0.01, 0.08, 0.28, 0.62])
    repeated_guest = rng.choice([0, 1], size=n_samples, p=[0.96, 0.04])
    prev_cancel = rng.choice([0, 1, 2], size=n_samples, p=[0.95, 0.04, 0.01])
    prev_not_cancel = np.where(repeated_guest == 1, rng.integers(1, 12, size=n_samples), 0)
    special_requests = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.52, 0.31, 0.13, 0.04])
    booking_status = rng.choice(BOOKING_STATUSES, size=n_samples, p=[0.32, 0.68])

    # Calibrated price model (€ / night) mirroring real hotel pricing drivers
    room_premium = {
        "Room_Type 1": 0.0,
        "Room_Type 2": 12.0,
        "Room_Type 3": 8.0,
        "Room_Type 4": 26.0,
        "Room_Type 5": 30.0,
        "Room_Type 6": 46.0,
        "Room_Type 7": 55.0,
    }
    meal_premium = {
        "Meal Plan 1": 6.0,
        "Meal Plan 2": 22.0,
        "Meal Plan 3": 30.0,
        "Not Selected": -6.0,
    }
    segment_premium = {
        "Online": 10.0,
        "Offline": -5.0,
        "Corporate": -10.0,
        "Aviation": 4.0,
        "Complementary": -55.0,
    }

    seasonal_effect = 14.0 * np.sin(2.0 * np.pi * (arrival_month - 3) / 12.0)
    base_price = (
        62.0
        + 14.0 * no_of_adults
        + 10.0 * no_of_children
        + np.array([room_premium[r] for r in room_type])
        + np.array([meal_premium[m] for m in meal_plan])
        + np.array([segment_premium[s] for s in market_segment])
        + seasonal_effect
        + 6.0 * special_requests
        + 4.0 * parking
        + 3.5 * (arrival_year - 2023)
        - 0.03 * lead_time
        - 12.0 * repeated_guest
        + rng.normal(0.0, 10.5, size=n_samples)
    ).clip(0.0, 400.0)

    df = pd.DataFrame(
        {
            "no_of_adults": no_of_adults,
            "no_of_children": no_of_children,
            "no_of_weekend_nights": no_of_weekend_nights,
            "no_of_week_nights": no_of_week_nights,
            "type_of_meal_plan": meal_plan,
            "required_car_parking_space": parking,
            "room_type_reserved": room_type,
            "lead_time": lead_time,
            "arrival_year": arrival_year,
            "arrival_month": arrival_month,
            "arrival_date": arrival_date,
            "market_segment_type": market_segment,
            "repeated_guest": repeated_guest,
            "no_of_previous_cancellations": prev_cancel,
            "no_of_previous_bookings_not_canceled": prev_not_cancel,
            "no_of_special_requests": special_requests,
            "booking_status": booking_status,
        }
    )
    y = assign_price_tier(pd.Series(base_price))
    return df, y
