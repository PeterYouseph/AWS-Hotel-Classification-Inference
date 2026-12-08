"""Structured JSON inference audit logger with optional Amazon DynamoDB persistence."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from src.config import Settings


class InferenceAuditLogger:
    """Emits structured JSON inference logs and optionally writes records to DynamoDB."""

    def __init__(self, settings: Settings, dynamo_resource: Any | None = None) -> None:
        self.settings = settings
        self._dynamo = dynamo_resource
        self._logger = logging.getLogger("hotel_inference")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
        self._logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))

    def _get_table(self) -> Any:
        if self._dynamo is None:
            self._dynamo = boto3.resource("dynamodb", region_name=self.settings.aws_region)
        return self._dynamo.Table(self.settings.dynamodb_table_name)

    def log_prediction(self, request_payload: dict[str, Any], response_payload: dict[str, Any]) -> None:
        item = {
            "log_id": str(uuid.uuid4()),
            "timestamp": datetime.now(UTC).isoformat(),
            "model_source": self.settings.model_source,
            "request": json.dumps(request_payload, default=str),
            "response": json.dumps(response_payload, default=str),
        }
        self._logger.info(json.dumps({"event": "inference_completed", **item}))

        if self.settings.dynamodb_logging_enabled:
            try:
                self._get_table().put_item(Item=item)
            except (ClientError, BotoCoreError) as exc:
                self._logger.warning("DynamoDB audit log skipped: %s", exc)
