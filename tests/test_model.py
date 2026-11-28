"""Tests for v1 model training pipeline (src/mp118/train.py)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from mp118.model_validation import REQUIRED_FEATURES
from mp118.train import (
    extract_features_and_target,
    get_feature_lists,
    load_params,
    train_v1,
)


def _make_synthetic_dataset(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic dataset matching the MP118 schema."""
    rng = np.random.default_rng(seed)
    boats = rng.choice(["country_boat", "motorised", "trawler"], size=n_rows)
    harbours = rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n_rows)
    trip_hours = rng.uniform(2.0, 12.0, size=n_rows)
    distance = rng.uniform(1.0, 50.0, size=n_rows)
    crew = rng.integers(2, 12, size=n_rows)
    wave = rng.uniform(0.2, 2.5, size=n_rows)
    temp = rng.uniform(24.0, 31.0, size=n_rows)
    net_len = rng.integers(100, 800, size=n_rows)

    boat_bonus = np.where(boats == "trawler", 250.0, np.where(boats == "motorised", 120.0, 40.0))
    catch_kg = (
        boat_bonus
        + 20.0 * trip_hours
        + 15.0 * crew
        + 0.25 * net_len
        + rng.normal(0.0, 10.0, size=n_rows)
    )
    dates = pd.date_range("2026-01-01", periods=n_rows, freq="D").strftime("%Y-%m-%d")

    return pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(n_rows)],
            "date": dates,
            "trip_hours": trip_hours,
            "distance_from_shore_km": distance,
            "crew": crew,
            "wave_height_m": wave,
            "water_temp_c": temp,
            "net_length_m": net_len,
            "boat": boats,
            "harbour": harbours,
            "kg_sold_at_auction": catch_kg * 0.98,
            "catch_kg": catch_kg,
        }
    )


def test_extract_features_excludes_leakage_and_metadata() -> None:
    params = load_params("params.yaml")
    _, _, required_features, target = get_feature_lists(params)
    df = _make_synthetic_dataset(20)
    X, y = extract_features_and_target(df, required_features, target)

    assert list(X.columns) == list(REQUIRED_FEATURES)
    for forbidden in ("record_id", "date", "kg_sold_at_auction", "catch_kg"):
        assert forbidden not in X.columns
    assert len(y) == 20


def test_train_v1_evaluates_three_models_and_saves_artifact(tmp_path: Path) -> None:
    train_csv = tmp_path / "train_cleaned.csv"
    df = _make_synthetic_dataset(90)
    df.to_csv(train_csv, index=False)

    model_out = tmp_path / "v1_model.joblib"
    summary_out = tmp_path / "v1_summary.json"

    summary = train_v1(
        params_path="params.yaml",
        train_path=train_csv,
        raw_train_path=train_csv,
        output_model_path=model_out,
        summary_path=summary_out,
        enable_mlflow=False,
    )

    assert model_out.exists()
    assert summary_out.exists()
    assert len(summary["candidates"]) >= 3
    assert summary["best_model_name"] in {
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    }
    assert summary["best_val_mae"] >= 0.0
    assert summary["data_sha256"] is not None

    loaded = joblib.load(model_out)
    preds = loaded.predict(df[list(REQUIRED_FEATURES)].head(5))
    assert len(preds) == 5
    assert np.all(np.isfinite(preds))
    assert np.issubdtype(np.asarray(preds).dtype, np.number)


def test_train_v1_raises_on_missing_feature(tmp_path: Path) -> None:
    train_csv = tmp_path / "bad_train.csv"
    df = _make_synthetic_dataset(30).drop(columns=["wave_height_m"])
    df.to_csv(train_csv, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        train_v1(
            params_path="params.yaml",
            train_path=train_csv,
            output_model_path=tmp_path / "m.joblib",
            summary_path=tmp_path / "s.json",
            enable_mlflow=False,
        )
