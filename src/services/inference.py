"""Cached multi-backend inference engine supporting Local, S3, and SageMaker Runtime."""

from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path
from typing import Any

import boto3
import joblib
import numpy as np
import pandas as pd

from src.config import PRICE_TIER_LABELS, Settings
from src.ml.train import train_and_evaluate
from src.schemas import HotelReservationInput, PredictionResponse


def _safe_extract_tar(archive_path: Path, target_dir: Path) -> Path:
    """Safely extract a tar.gz model archive, preventing path traversal."""
    resolved_target = target_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (resolved_target / member.name).resolve()
            if not str(member_path).startswith(str(resolved_target)):
                raise ValueError(f"Unsafe tar archive member detected: {member.name}")
        tar.extractall(path=resolved_target)
    return resolved_target


class InferenceService:
    """Loads the trained ML pipeline once and serves low-latency single & batch predictions."""

    def __init__(
        self,
        settings: Settings,
        *,
        s3_client: Any | None = None,
        sagemaker_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self._s3_client = s3_client
        self._sagemaker_client = sagemaker_client
        self._artifact: dict[str, Any] | None = None
        self._metrics: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._artifact is not None or self.settings.model_source == "sagemaker"

    @property
    def model_name(self) -> str:
        if self.settings.model_source == "sagemaker":
            return f"SageMaker ({self.settings.sagemaker_endpoint_name})"
        if self._artifact is not None:
            return str(self._artifact.get("model_name", "Unknown"))
        return "Unloaded"

    def load(self) -> None:
        """Load and cache the model artifact once at startup."""
        if self.settings.model_source == "sagemaker":
            self._load_metrics_if_present()
            return

        model_path = Path(self.settings.model_artifact_path)

        if self.settings.model_source == "s3":
            model_path = self._download_from_s3(model_path)
        elif not model_path.exists():
            # Auto-bootstrap reproducible model if artifact has not been generated yet
            train_and_evaluate(
                model_out=model_path,
                metrics_out=Path(self.settings.metrics_artifact_path),
            )

        self._artifact = joblib.load(model_path)
        self._load_metrics_if_present()

    def _download_from_s3(self, destination: Path) -> Path:
        client = self._s3_client or boto3.client("s3", region_name=self.settings.aws_region)
        destination.parent.mkdir(parents=True, exist_ok=True)
        key = self.settings.s3_model_key

        if key.endswith(".tar.gz"):
            archive = destination.parent / "model.tar.gz"
            client.download_file(self.settings.s3_bucket_name, key, str(archive))
            extracted = _safe_extract_tar(archive, destination.parent)
            joblib_candidates = list(extracted.glob("*.joblib"))
            if joblib_candidates:
                return joblib_candidates[0]
            raise FileNotFoundError(f"No .joblib artifact found inside {archive}")

        client.download_file(self.settings.s3_bucket_name, key, str(destination))
        return destination

    def _load_metrics_if_present(self) -> None:
        metrics_path = Path(self.settings.metrics_artifact_path)
        if metrics_path.exists():
            self._metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    def get_model_info(self) -> dict[str, Any]:
        if not self.is_loaded:
            self.load()
        return {
            "model_name": self.model_name,
            "model_source": self.settings.model_source,
            "price_tiers": PRICE_TIER_LABELS,
            "evaluation": self._metrics or {},
        }

    def predict_batch(self, records: list[HotelReservationInput]) -> list[PredictionResponse]:
        """Run vectorized inference for 1..N reservation records."""
        if not self.is_loaded:
            self.load()

        start = time.perf_counter()
        df = pd.DataFrame([rec.model_dump() for rec in records])

        if self.settings.model_source == "sagemaker":
            probs_matrix = self._invoke_sagemaker(df)
        else:
            assert self._artifact is not None
            pipeline = self._artifact["pipeline"]
            probs_matrix = np.asarray(pipeline.predict_proba(df), dtype=float)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        per_record_ms = round(elapsed_ms / max(len(records), 1), 2)

        results: list[PredictionResponse] = []
        for probs in probs_matrix:
            class_idx = int(np.argmax(probs))
            tier = class_idx + 1  # Map 0..2 -> 1..3
            tier_meta = PRICE_TIER_LABELS[tier]
            prob_map = {str(idx + 1): round(float(p), 4) for idx, p in enumerate(probs)}
            results.append(
                PredictionResponse(
                    price_tier=tier,
                    tier_label=tier_meta["label"],
                    price_range=tier_meta["range"],
                    confidence=round(float(probs[class_idx]), 4),
                    probabilities=prob_map,
                    model_name=self.model_name,
                    model_source=self.settings.model_source,
                    latency_ms=per_record_ms,
                )
            )
        return results

    def _invoke_sagemaker(self, df: pd.DataFrame) -> np.ndarray:
        client = self._sagemaker_client or boto3.client(
            "sagemaker-runtime", region_name=self.settings.aws_region
        )
        payload = df.to_json(orient="records")
        response = client.invoke_endpoint(
            EndpointName=self.settings.sagemaker_endpoint_name,
            ContentType="application/json",
            Body=payload.encode("utf-8"),
        )
        parsed = json.loads(response["Body"].read().decode("utf-8"))
        arr = np.asarray(parsed, dtype=float)
        return arr if arr.ndim == 2 else arr.reshape(1, -1)
