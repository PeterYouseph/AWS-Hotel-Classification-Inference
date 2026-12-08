"""Integration tests for FastAPI routes, S3/SageMaker backends, DynamoDB audit log, and Lambda."""

import io
import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from handler import lambda_handler
from src.api.app import create_app
from src.config import Settings
from src.ml.train import train_and_evaluate
from src.schemas import HotelReservationInput
from src.services.audit_log import InferenceAuditLogger
from src.services.inference import InferenceService

SAMPLE_PAYLOAD = {
    "no_of_adults": 2,
    "no_of_children": 1,
    "no_of_weekend_nights": 2,
    "no_of_week_nights": 3,
    "type_of_meal_plan": "Meal Plan 2",
    "required_car_parking_space": 1,
    "room_type_reserved": "Room_Type 6",
    "lead_time": 30,
    "arrival_year": 2025,
    "arrival_month": 7,
    "arrival_date": 18,
    "market_segment_type": "Online",
    "repeated_guest": 0,
    "no_of_previous_cancellations": 0,
    "no_of_previous_bookings_not_canceled": 0,
    "no_of_special_requests": 2,
    "booking_status": "Not_Canceled",
}


def test_fastapi_health_model_info_single_and_batch_predictions(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    train_and_evaluate(synthetic_rows=1000, model_out=model_path, metrics_out=metrics_path)

    settings = Settings(
        model_source="local",
        model_artifact_path=model_path,
        metrics_artifact_path=metrics_path,
    )
    client = TestClient(create_app(settings_override=settings))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is True

    info = client.get("/api/v1/model/info")
    assert info.status_code == 200
    assert "evaluation" in info.json()
    assert len(info.json()["evaluation"]["benchmarks"]) == 4

    pred = client.post("/api/v1/predict", json=SAMPLE_PAYLOAD)
    assert pred.status_code == 200
    body = pred.json()
    assert body["price_tier"] in (1, 2, 3)
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.01

    batch = client.post(
        "/api/v1/predict/batch",
        json={"records": [SAMPLE_PAYLOAD, {**SAMPLE_PAYLOAD, "room_type_reserved": "Room_Type 1", "market_segment_type": "Complementary"}]},
    )
    assert batch.status_code == 200
    assert batch.json()["count"] == 2

    bad = client.post("/api/v1/predict", json={"no_of_adults": -5, "lead_time": 10, "arrival_month": 7, "arrival_date": 1})
    assert bad.status_code == 422


def test_sagemaker_backend_invokes_runtime_endpoint():
    mock_sm = MagicMock()
    mock_sm.invoke_endpoint.return_value = {
        "Body": io.BytesIO(json.dumps([[0.05, 0.20, 0.75]]).encode("utf-8"))
    }
    settings = Settings(model_source="sagemaker", sagemaker_endpoint_name="test-xgb-ep")
    svc = InferenceService(settings, sagemaker_client=mock_sm)

    res = svc.predict_batch([HotelReservationInput(**SAMPLE_PAYLOAD)])[0]
    assert res.price_tier == 3
    assert res.tier_label == "Premium"
    assert res.confidence == 0.75
    mock_sm.invoke_endpoint.assert_called_once()


def test_s3_backend_downloads_model_once(tmp_path: Path):
    src_model = tmp_path / "src_model.joblib"
    src_metrics = tmp_path / "src_metrics.json"
    train_and_evaluate(synthetic_rows=600, model_out=src_model, metrics_out=src_metrics)

    mock_s3 = MagicMock()

    def _fake_download(bucket, key, filename):
        Path(filename).write_bytes(src_model.read_bytes())

    mock_s3.download_file.side_effect = _fake_download

    dest_model = tmp_path / "downloaded" / "model.joblib"
    settings = Settings(
        model_source="s3",
        model_artifact_path=dest_model,
        metrics_artifact_path=src_metrics,
        s3_bucket_name="test-bucket",
        s3_model_key="models/model.joblib",
    )
    svc = InferenceService(settings, s3_client=mock_s3)
    svc.predict_batch([HotelReservationInput(**SAMPLE_PAYLOAD)])
    svc.predict_batch([HotelReservationInput(**SAMPLE_PAYLOAD)])
    # Cached in memory: only downloaded once!
    assert mock_s3.download_file.call_count == 1


def test_dynamodb_audit_logger_writes_when_enabled():
    mock_dynamo = MagicMock()
    mock_table = MagicMock()
    mock_dynamo.Table.return_value = mock_table

    settings = Settings(dynamodb_logging_enabled=True, dynamodb_table_name="test-logs")
    logger = InferenceAuditLogger(settings, dynamo_resource=mock_dynamo)
    logger.log_prediction({"lead_time": 10}, {"price_tier": 2})
    assert mock_table.put_item.call_count == 1


def test_aws_lambda_mangum_handler_health():
    event = {
        "version": "2.0",
        "routeKey": "GET /health",
        "rawPath": "/health",
        "rawQueryString": "",
        "headers": {"host": "example.execute-api.us-east-1.amazonaws.com"},
        "requestContext": {
            "http": {
                "method": "GET",
                "path": "/health",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "pytest",
            }
        },
        "isBase64Encoded": False,
    }
    result = lambda_handler(event, None)
    assert result["statusCode"] == 200
    assert '"status":"ok"' in result["body"]
