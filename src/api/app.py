"""FastAPI inference server exposing single, batch, and model-benchmark endpoints."""

from fastapi import FastAPI, HTTPException

from src.config import Settings, get_settings
from src.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    HotelReservationInput,
    PredictionResponse,
)
from src.services.audit_log import InferenceAuditLogger
from src.services.inference import InferenceService


def create_app(
    settings_override: Settings | None = None,
    inference_override: InferenceService | None = None,
) -> FastAPI:
    """Create and configure the Hotel Classification FastAPI application."""
    settings = settings_override or get_settings()
    inference = inference_override or InferenceService(settings)
    audit_logger = InferenceAuditLogger(settings)

    app = FastAPI(
        title="Hotel Price-Tier Classification Inference API",
        version="2.0.0",
        description=(
            "End-to-end MLOps inference service classifying hotel reservations into Economy (1), "
            "Mid-Range (2), or Premium (3) price tiers. Supports local bundled artifacts, "
            "Amazon S3 model loading, Amazon SageMaker Runtime endpoints, and DynamoDB audit logging."
        ),
    )

    @app.get("/", response_model=HealthResponse, tags=["Health"])
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health() -> HealthResponse:
        if not inference.is_loaded:
            inference.load()
        return HealthResponse(
            status="ok",
            service="hotel-classification-inference",
            version=app.version,
            model_source=settings.model_source,
            model_loaded=inference.is_loaded,
            model_name=inference.model_name,
        )

    @app.get("/api/v1/model/info", tags=["Model"])
    def model_info() -> dict:
        return inference.get_model_info()

    @app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
    def predict_single(payload: HotelReservationInput) -> PredictionResponse:
        try:
            result = inference.predict_batch([payload])[0]
            audit_logger.log_prediction(payload.model_dump(), result.model_dump())
            return result
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    @app.post("/api/v1/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        try:
            predictions = inference.predict_batch(payload.records)
            return BatchPredictionResponse(count=len(predictions), predictions=predictions)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Batch inference error: {exc}") from exc

    return app


app = create_app()
