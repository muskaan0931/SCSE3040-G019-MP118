"""FastAPI application exposing the MP118 champion model."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mp118.model_validation import load_champion_model, predict_records


class JsonFormatter(logging.Formatter):
    """Format each log record as one structured JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "event_data"):
            payload.update(record.event_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


logger = logging.getLogger("mp118.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


class PredictionRequest(BaseModel):
    """The eight features accepted by POST /predict."""

    model_config = ConfigDict(extra="forbid")

    trip_hours: float | None
    distance_from_shore_km: float | None = Field(le=150)
    crew: float | None
    wave_height_m: float | None = Field(ge=0)
    water_temp_c: float | None
    net_length_m: float | None
    boat: str | None
    harbour: str | None


class PredictionResponse(BaseModel):
    prediction: float


@lru_cache(maxsize=1)
def get_model() -> Any:
    """Load the champion artifact once per application process."""
    model_path = Path(os.getenv("MP118_MODEL_PATH", "models/model.joblib"))
    return load_champion_model(model_path)


app = FastAPI(
    title="MP118 Fishing Boat Catch Prediction API",
    description="Predicts fish catch in kilograms using the registered champion model.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return the required service health response."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Validate one trip record and return its predicted catch in kilograms."""
    input_data = request.model_dump()
    try:
        model = get_model()
        prediction = predict_records(model, input_data)[0]
    except (FileNotFoundError, ValueError, TypeError) as exc:
        logger.error(
            "Prediction failed",
            extra={"event_data": {"event": "prediction_failed", "error": str(exc)}},
        )
        raise HTTPException(status_code=500, detail="Prediction could not be generated.") from exc

    logger.info(
        "Prediction completed",
        extra={
            "event_data": {
                "event": "prediction_completed",
                "features": input_data,
                "prediction_kg": prediction,
            },
        },
    )
    return PredictionResponse(prediction=prediction)
