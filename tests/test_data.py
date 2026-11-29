"""Unit tests for data validation and preprocessing modules.

Uses synthetic in-memory fixtures so tests remain self-contained and
pass in CI environments without requiring raw external CSVs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mp118.data_validation import (
    check_data_leakage,
    check_duplicate_rows,
    check_sentinel_values,
    check_spelling_variants,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
)
from mp118.preprocessing import (
    CANONICAL_BOAT_CATEGORIES,
    clean_dataset,
    normalize_boat_spelling,
)


@pytest.fixture
def synthetic_raw_data() -> pd.DataFrame:
    """Create a small synthetic dataset mirroring MP118 schema and data issues."""
    data = {
        "record_id": [f"R{i:04d}" for i in range(1, 21)],
        "date": [
            "2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05",
            "2026-03-06", "2026-03-07", "2026-03-08", "2026-03-09", "2026-03-10",
            "2026-03-11", "2026-03-12", "2026-03-13", "2026-03-14", "2026-03-15",
            "2026-03-16", "2026-03-17", "2026-03-18", "2026-03-19", "2026-03-20",
        ],
        "trip_hours": [10.0 + (i % 5) for i in range(20)],
        "distance_from_shore_km": [25.0 + (i % 10) for i in range(20)],
        "crew": [4 + (i % 4) for i in range(20)],
        "wave_height_m": [0.3] * 16 + [1.5, 1.8, 1.2, 1.4],  # stuck sensor at 0.3 for first 16 days
        "water_temp_c": [26.0, 27.5, 999.0, 26.5, 999.0, 27.0, 999.0, 999.0, 999.0, 999.0] + [27.0] * 10,
        "net_length_m": [800 + i * 10 for i in range(20)],
        "boat": [
            "trawler", "trawler ", "TRAWLER", "tra.",
            "country_boat", "Country_Boat", "cou.", "country boat",
            "motorised", "Motorised", "MOTORISED", "mot.",
            "trawler", "country_boat", "motorised",
            "trawler", "country_boat", "motorised",
            "trawler", "motorised",
        ],
        "harbour": ["Lagoon", "North Jetty", "South Jetty", "Lagoon"] * 5,
        "kg_sold_at_auction": [300.0 + i * 15.0 for i in range(20)],
        "catch_kg": [302.0 + i * 15.0 for i in range(20)],  # almost identical to kg_sold_at_auction
    }
    df = pd.DataFrame(data)
    # Add 2 duplicate rows to test duplicate detection
    df = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    return df


def test_detect_duplicate_rows(synthetic_raw_data: pd.DataFrame) -> None:
    res = check_duplicate_rows(synthetic_raw_data)
    assert res["present"] is True
    assert res["count"] == 2


def test_detect_data_leakage(synthetic_raw_data: pd.DataFrame) -> None:
    holdout_features = synthetic_raw_data.drop(columns=["kg_sold_at_auction", "catch_kg"])
    res = check_data_leakage(synthetic_raw_data, holdout_features, target_col="catch_kg")
    assert res["present"] is True
    assert res["column"] == "kg_sold_at_auction"
    assert res["correlation"] > 0.99


def test_detect_sentinel_values(synthetic_raw_data: pd.DataFrame) -> None:
    res = check_sentinel_values(synthetic_raw_data)
    assert res["present"] is True
    assert res["column"] == "water_temp_c"
    assert res["value"] == 999.0
    assert res["count"] == 6


def test_detect_stuck_sensor(synthetic_raw_data: pd.DataFrame) -> None:
    res = check_stuck_sensor(synthetic_raw_data, min_run_days=5)
    assert res["present"] is True
    assert res["column"] == "wave_height_m"
    assert res["start_date"] == "2026-03-01"
    assert res["value"] == 0.3


def test_detect_target_typos_absent(synthetic_raw_data: pd.DataFrame) -> None:
    res = check_target_typos(synthetic_raw_data)
    assert res["present"] is False
    assert res["count"] is None


def test_detect_spelling_variants(synthetic_raw_data: pd.DataFrame) -> None:
    res = check_spelling_variants(synthetic_raw_data)
    assert res["present"] is True
    assert res["column"] == "boat"
    assert res["true_levels"] == 3


def test_normalize_boat_spelling() -> None:
    assert normalize_boat_spelling("trawler ") == "trawler"
    assert normalize_boat_spelling("TRAWLER") == "trawler"
    assert normalize_boat_spelling("tra.") == "trawler"
    assert normalize_boat_spelling("country boat") == "country_boat"
    assert normalize_boat_spelling("Country_Boat") == "country_boat"
    assert normalize_boat_spelling("cou.") == "country_boat"
    assert normalize_boat_spelling("mot.") == "motorised"
    assert normalize_boat_spelling("MOTORISED") == "motorised"


def test_clean_dataset_full_pipeline(synthetic_raw_data: pd.DataFrame) -> None:
    raw_len = len(synthetic_raw_data)
    cleaned, medians = clean_dataset(synthetic_raw_data, is_train=True)

    # 1. Duplicates removed
    assert len(cleaned) == raw_len - 2

    # 2. Leakage column excluded
    assert "kg_sold_at_auction" not in cleaned.columns
    assert "catch_kg" in cleaned.columns

    # 3. Sentinel values replaced
    assert (cleaned["water_temp_c"] >= 500).sum() == 0
    assert not cleaned["water_temp_c"].isna().any()

    # 4. Stuck sensor values imputed
    stuck_period = (cleaned["date"] >= "2026-03-03") & (cleaned["date"] <= "2026-03-20")
    assert not (stuck_period & (cleaned["wave_height_m"] == 0.3)).any()

    # 5. Boat categories normalized
    unique_boats = set(cleaned["boat"].unique())
    assert unique_boats.issubset(set(CANONICAL_BOAT_CATEGORIES))


def test_clean_dataset_reproducibility(synthetic_raw_data: pd.DataFrame) -> None:
    cleaned1, med1 = clean_dataset(synthetic_raw_data, is_train=True)
    cleaned2, med2 = clean_dataset(synthetic_raw_data, is_train=True)

    pd.testing.assert_frame_equal(cleaned1, cleaned2)
    assert med1 == med2
