"""Champion model validation and FastAPI deployment integration helpers for MP118."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

NUMERIC_FEATURES: tuple[str, ...] = (
    "trip_hours",
    "distance_from_shore_km",
    "crew",
    "wave_height_m",
    "water_temp_c",
    "net_length_m",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "boat",
    "harbour",
)

REQUIRED_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_champion_model(model_path: str | Path = "models/model.joblib") -> Any:
    """Load and return the serialized champion model pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Champion model artifact not found at '{path}'.")
    try:
        model = joblib.load(path)
    except Exception as exc:
        raise ValueError(f"Failed to load model artifact from '{path}': {exc}") from exc
    if not hasattr(model, "predict"):
        raise ValueError(f"Loaded object from '{path}' does not implement predict().")
    return model


def prepare_feature_dataframe(
    records: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> pd.DataFrame:
    """Convert input records to a validated DataFrame with exact REQUIRED_FEATURES order."""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    elif isinstance(records, Mapping):
        df = pd.DataFrame([records])
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        if len(records) == 0:
            raise ValueError("Input records sequence is empty.")
        df = pd.DataFrame(list(records))
    else:
        raise TypeError("Unsupported input type for prediction records.")

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    missing = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    df = df[list(REQUIRED_FEATURES)].copy()

    for col in NUMERIC_FEATURES:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric: {exc}") from exc

    for col in CATEGORICAL_FEATURES:
        # Preserve None/NaN for imputer if missing, otherwise ensure string.
        df[col] = df[col].where(df[col].isna(), df[col].astype(str))

    return df


def predict_records(
    model: Any,
    records: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> list[float]:
    """Run inference with the champion model and validate numeric finite outputs."""
    df = prepare_feature_dataframe(records)
    raw_preds = model.predict(df)
    preds = np.asarray(raw_preds, dtype=float)

    if preds.ndim != 1 or len(preds) != len(df):
        raise ValueError(
            f"Expected {len(df)} 1-D predictions, got shape {preds.shape}."
        )
    if not np.all(np.isfinite(preds)):
        raise ValueError("Model produced non-finite (NaN or Inf) predictions.")

    return [float(val) for val in preds]


def validate_champion_model(
    model_path: str | Path = "models/model.joblib",
) -> dict[str, Any]:
    """Run all deployment readiness checks on the champion model artifact."""
    path = Path(model_path)
    model = load_champion_model(path)

    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        if expected != list(REQUIRED_FEATURES):
            raise ValueError(
                f"Model feature_names_in_ {expected} does not match "
                f"REQUIRED_FEATURES {list(REQUIRED_FEATURES)}."
            )

    # 1. Valid standard sample + unknown categorical value check
    sample_records = [
        {
            "trip_hours": 6.5,
            "distance_from_shore_km": 18.0,
            "crew": 5,
            "wave_height_m": 1.2,
            "water_temp_c": 27.5,
            "net_length_m": 450,
            "boat": "trawler",
            "harbour": "Lagoon",
        },
        {
            "trip_hours": 4.0,
            "distance_from_shore_km": 10.0,
            "crew": 3,
            "wave_height_m": 0.8,
            "water_temp_c": 26.0,
            "net_length_m": 300,
            "boat": "unseen_boat_type",
            "harbour": "unseen_harbour",
        },
    ]
    preds = predict_records(model, sample_records)
    if len(preds) != len(sample_records):
        raise ValueError("Prediction count mismatch on sample records.")

    # 2. Missing value imputation check
    missing_val_record = {
        "trip_hours": np.nan,
        "distance_from_shore_km": 12.0,
        "crew": 4,
        "wave_height_m": 1.0,
        "water_temp_c": 27.0,
        "net_length_m": 350,
        "boat": "motorised",
        "harbour": None,
    }
    missing_preds = predict_records(model, [missing_val_record])
    if len(missing_preds) != 1:
        raise ValueError("Prediction count mismatch on missing-value record.")

    # 3. Missing required column rejection check
    incomplete_df = pd.DataFrame([sample_records[0]]).drop(columns=["harbour"])
    try:
        prepare_feature_dataframe(incomplete_df)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when required feature is missing.")

    return {
        "status": "valid",
        "model_path": str(path),
        "required_features": list(REQUIRED_FEATURES),
        "sample_predictions": preds,
        "missing_value_prediction": missing_preds[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate champion model artifact.")
    parser.add_argument(
        "--model-path",
        default="models/model.joblib",
        help="Path to champion model joblib artifact",
    )
    args = parser.parse_args()
    report = validate_champion_model(args.model_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
