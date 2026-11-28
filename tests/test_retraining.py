"""Tests for chronological v2 retraining and promotion rule (src/mp118/retraining.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mp118.retraining import (
    chronological_split,
    evaluate_promotion_rule,
    retrain_v2,
)
from mp118.train import train_v1


def _make_dated_df(start_date: str, n_rows: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_rows, freq="D").strftime("%Y-%m-%d")
    # Shuffle rows intentionally to verify chronological sorting restores order.
    perm = rng.permutation(n_rows)
    boats = rng.choice(["country_boat", "motorised", "trawler"], size=n_rows)
    harbours = rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n_rows)
    trip_hours = rng.uniform(2.0, 10.0, size=n_rows)
    distance = rng.uniform(2.0, 40.0, size=n_rows)
    crew = rng.integers(2, 10, size=n_rows)
    wave = rng.uniform(0.3, 2.0, size=n_rows)
    temp = rng.uniform(25.0, 30.0, size=n_rows)
    net_len = rng.integers(150, 700, size=n_rows)
    catch_kg = 100.0 + 18.0 * trip_hours + 12.0 * crew + rng.normal(0.0, 5.0, size=n_rows)

    df = pd.DataFrame(
        {
            "record_id": [f"L{i:05d}" for i in range(n_rows)],
            "date": dates,
            "trip_hours": trip_hours,
            "distance_from_shore_km": distance,
            "crew": crew,
            "wave_height_m": wave,
            "water_temp_c": temp,
            "net_length_m": net_len,
            "boat": boats,
            "harbour": harbours,
            "kg_sold_at_auction": catch_kg * 0.99,
            "catch_kg": catch_kg,
        }
    )
    return df.iloc[perm].reset_index(drop=True)


def test_chronological_split_is_sorted_and_70_30() -> None:
    df = _make_dated_df("2026-07-01", 100)
    retrain_df, check_df = chronological_split(df, date_col="date", split_ratio=0.7)

    assert len(retrain_df) == 70
    assert len(check_df) == 30
    assert pd.to_datetime(retrain_df["date"]).is_monotonic_increasing
    assert pd.to_datetime(check_df["date"]).is_monotonic_increasing
    assert pd.to_datetime(retrain_df["date"]).max() < pd.to_datetime(check_df["date"]).min()
    assert set(retrain_df["record_id"]).isdisjoint(set(check_df["record_id"]))


def test_promotion_occurs_at_exact_15_percent() -> None:
    improvement, promoted, decision = evaluate_promotion_rule(
        mae_v1=100.0, mae_v2=85.0, threshold=0.15
    )
    assert improvement == pytest.approx(0.15)
    assert promoted is True
    assert decision == "promote"


def test_promotion_does_not_occur_below_15_percent() -> None:
    improvement, promoted, decision = evaluate_promotion_rule(
        mae_v1=100.0, mae_v2=85.1, threshold=0.15
    )
    assert improvement < 0.15
    assert promoted is False
    assert decision == "keep"


def test_retrain_v2_end_to_end_excludes_check_split(tmp_path: Path) -> None:
    train_df = _make_dated_df("2026-01-01", 80, seed=1)
    later_df = _make_dated_df("2026-07-01", 60, seed=2)

    train_csv = tmp_path / "train_cleaned.csv"
    later_csv = tmp_path / "later.csv"
    train_df.to_csv(train_csv, index=False)
    later_df.to_csv(later_csv, index=False)

    v1_path = tmp_path / "v1_model.joblib"
    v2_path = tmp_path / "v2_model.joblib"
    champ_path = tmp_path / "model.joblib"
    summary_path = tmp_path / "v1_summary.json"
    comp_path = tmp_path / "model_comparison.json"

    train_v1(
        params_path="params.yaml",
        train_path=train_csv,
        raw_train_path=train_csv,
        output_model_path=v1_path,
        summary_path=summary_path,
        enable_mlflow=False,
    )

    report = retrain_v2(
        params_path="params.yaml",
        train_path=train_csv,
        later_path=later_csv,
        v1_model_path=v1_path,
        v2_model_path=v2_path,
        champion_model_path=champ_path,
        comparison_path=comp_path,
        enable_mlflow=False,
    )

    assert report["later_total_rows"] == 60
    assert report["later_retrain_rows"] == 42
    assert report["later_check_rows"] == 18
    assert report["decision"] in {"promote", "keep"}
    assert report["champion_version"] in {"v1", "v2"}
    assert v2_path.exists()
    assert champ_path.exists()
    assert comp_path.exists()
