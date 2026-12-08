"""Typed application settings and price-tier domain definitions."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent

PRICE_TIER_LABELS: dict[int, dict[str, str]] = {
    1: {"label": "Economy", "range": "<= €85 / night"},
    2: {"label": "Mid-Range", "range": "€85 – €115 / night"},
    3: {"label": "Premium", "range": ">= €115 / night"},
}

MEAL_PLANS = ("Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected")
ROOM_TYPES = (
    "Room_Type 1",
    "Room_Type 2",
    "Room_Type 3",
    "Room_Type 4",
    "Room_Type 5",
    "Room_Type 6",
    "Room_Type 7",
)
MARKET_SEGMENTS = ("Aviation", "Complementary", "Corporate", "Offline", "Online")
BOOKING_STATUSES = ("Canceled", "Not_Canceled")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    model_source: Literal["local", "s3", "sagemaker"] = "local"
    model_artifact_path: Path = ROOT_DIR / "artifacts" / "model.joblib"
    metrics_artifact_path: Path = ROOT_DIR / "artifacts" / "metrics.json"

    aws_region: str = "us-east-1"
    s3_bucket_name: str = "hotel-classification-models"
    s3_model_key: str = "models/model.joblib"
    sagemaker_endpoint_name: str = "hotel-price-tier-xgboost"

    dynamodb_logging_enabled: bool = False
    dynamodb_table_name: str = "hotel-inference-logs"
    log_level: str = "INFO"


def get_settings() -> Settings:
    return Settings()
