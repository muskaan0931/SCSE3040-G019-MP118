"""Tests for model validation, deployment contract, and holdout predictions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mp118.model_validation import (
    REQUIRED_FEATURES,
    load_champion_model,
    predict_records,
    validate_champion_model,
)
from mp118.predict import generate_holdout_predictions
from mp118.train import train_v1


def _build_and_save_model(tmp_path: Path) -> Path:
    rng = np.random.default_rng(99)
    n_rows = 60
    df = pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(n_rows)],
            "date": pd.date_range("2026-01-01", periods=n_rows, freq="D").strftime("%Y-%m-%d"),
            "trip_hours": rng.uniform(2.0, 10.0, size=n_rows),
            "distance_from_shore_km": rng.uniform(2.0, 40.0, size=n_rows),
            "crew": rng.integers(2, 10, size=n_rows),
            "wave_height_m": rng.uniform(0.3, 2.0, size=n_rows),
            "water_temp_c": rng.uniform(25.0, 30.0, size=n_rows),
            "net_length_m": rng.integers(150, 700, size=n_rows),
            "boat": rng.choice(["country_boat", "motorised", "trawler"], size=n_rows),
            "harbour": rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n_rows),
            "catch_kg": rng.uniform(100.0, 600.0, size=n_rows),
        }
    )
    train_csv = tmp_path / "train.csv"
    df.to_csv(train_csv, index=False)

    model_path = tmp_path / "model.joblib"
    train_v1(
        params_path="params.yaml",
        train_path=train_csv,
        raw_train_path=train_csv,
        output_model_path=model_path,
        summary_path=tmp_path / "summary.json",
        enable_mlflow=False,
    )
    return model_path


def test_validate_champion_model_passes_and_handles_missing_column(tmp_path: Path) -> None:
    model_path = _build_and_save_model(tmp_path)
    report = validate_champion_model(model_path)
    assert report["status"] == "valid"
    assert report["required_features"] == list(REQUIRED_FEATURES)

    model = load_champion_model(model_path)
    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_records(model, [{"trip_hours": 5.0}])

    with pytest.raises(ValueError, match="must be numeric"):
        predict_records(
            model,
            [
                {
                    "trip_hours": "not-a-number",
                    "distance_from_shore_km": 10.0,
                    "crew": 4,
                    "wave_height_m": 1.0,
                    "water_temp_c": 27.0,
                    "net_length_m": 300,
                    "boat": "trawler",
                    "harbour": "Lagoon",
                }
            ],
        )


def test_generate_holdout_predictions_schema_and_count(tmp_path: Path) -> None:
    model_path = _build_and_save_model(tmp_path)

    n_holdout = 25
    holdout_df = pd.DataFrame(
        {
            "record_id": [f"H{i:05d}" for i in range(n_holdout)],
            "date": ["2026-09-01"] * n_holdout,
            "trip_hours": [5.5] * n_holdout,
            "distance_from_shore_km": [15.0] * n_holdout,
            "crew": [5] * n_holdout,
            "wave_height_m": [1.1] * n_holdout,
            "water_temp_c": [27.0] * n_holdout,
            "net_length_m": [400] * n_holdout,
            "boat": ["trawler"] * n_holdout,
            "harbour": ["Lagoon"] * n_holdout,
        }
    )
    holdout_csv = tmp_path / "holdout_features.csv"
    out_csv = tmp_path / "holdout_predictions.csv"
    holdout_df.to_csv(holdout_csv, index=False)

    result = generate_holdout_predictions(
        params_path="params.yaml",
        holdout_path=holdout_csv,
        model_path=model_path,
        output_path=out_csv,
    )

    assert result["input_rows"] == n_holdout
    assert result["output_rows"] == n_holdout
    assert out_csv.exists()

    pred_df = pd.read_csv(out_csv)
    assert list(pred_df.columns) == ["record_id", "prediction"]
    assert len(pred_df) == n_holdout
    assert list(pred_df["record_id"]) == list(holdout_df["record_id"])
    assert np.all(np.isfinite(pred_df["prediction"].to_numpy(dtype=float)))
