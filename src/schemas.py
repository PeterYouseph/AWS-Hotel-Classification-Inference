"""Pydantic v2 request and response schemas for Hotel Classification Inference API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HotelReservationInput(BaseModel):
    """Single hotel reservation feature payload aligned with the Kaggle Hotel Reservations schema."""

    model_config = ConfigDict(extra="ignore")

    no_of_adults: int = Field(..., ge=0, le=20, examples=[2])
    no_of_children: int = Field(default=0, ge=0, le=10, examples=[1])
    no_of_weekend_nights: int = Field(default=1, ge=0, le=30, examples=[2])
    no_of_week_nights: int = Field(default=2, ge=0, le=60, examples=[3])
    type_of_meal_plan: Literal["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"] = (
        Field(default="Meal Plan 1")
    )
    required_car_parking_space: int = Field(default=0, ge=0, le=1)
    room_type_reserved: Literal[
        "Room_Type 1",
        "Room_Type 2",
        "Room_Type 3",
        "Room_Type 4",
        "Room_Type 5",
        "Room_Type 6",
        "Room_Type 7",
    ] = Field(default="Room_Type 4")
    lead_time: int = Field(..., ge=0, le=730, examples=[45])
    arrival_year: int = Field(default=2025, ge=2017, le=2030, examples=[2025])
    arrival_month: int = Field(..., ge=1, le=12, examples=[7])
    arrival_date: int = Field(..., ge=1, le=31, examples=[15])
    market_segment_type: Literal["Aviation", "Complementary", "Corporate", "Offline", "Online"] = (
        Field(default="Online")
    )
    repeated_guest: int = Field(default=0, ge=0, le=1)
    no_of_previous_cancellations: int = Field(default=0, ge=0, le=50)
    no_of_previous_bookings_not_canceled: int = Field(default=0, ge=0, le=100)
    no_of_special_requests: int = Field(default=1, ge=0, le=10, examples=[2])
    booking_status: Literal["Canceled", "Not_Canceled"] = Field(default="Not_Canceled")


class BatchPredictionRequest(BaseModel):
    records: list[HotelReservationInput] = Field(..., min_length=1, max_length=200)


class PredictionResponse(BaseModel):
    price_tier: int = Field(..., ge=1, le=3, description="Predicted price tier (1=Economy, 2=Mid-Range, 3=Premium)")
    tier_label: str
    price_range: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_name: str
    model_source: Literal["local", "s3", "sagemaker"]
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    model_source: Literal["local", "s3", "sagemaker"]
    model_loaded: bool
    model_name: str
