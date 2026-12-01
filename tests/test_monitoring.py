"""Unit tests for PSI drift monitoring and harbour-wise MAE (src/mp118/monitoring.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mp118.monitoring import (
    compute_mae_by_group,
    compute_psi,
    compute_psi_report,
    run_monitoring,
)
from mp118.retraining import evaluate_monitoring_trigger
from mp118.train import load_params, train_v1


def _make_synthetic_frame(
    n_rows: int = 120,
    seed: int = 10,
    temp_shift: float = 0.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    boats = rng.choice(["country_boat", "motorised", "trawler"], size=n_rows)
    harbours = np.tile(["North Jetty", "South Jetty", "Lagoon"], n_rows // 3 + 1)[:n_rows]
    trip_hours = rng.uniform(3.0, 12.0, size=n_rows)
    distance = rng.uniform(5.0, 45.0, size=n_rows)
    crew = rng.integers(2, 10, size=n_rows)
    wave = rng.uniform(0.3, 2.2, size=n_rows)
    temp = rng.uniform(24.0, 30.0, size=n_rows) + temp_shift
    net_len = rng.integers(200, 800, size=n_rows)
    catch_kg = (
        100.0
        + 20.0 * trip_hours
        + 12.0 * crew
        + 0.2 * net_len
        + rng.normal(0.0, 5.0, size=n_rows)
    )
    return pd.DataFrame(
        {
            "record_id": [f"R{seed}_{i:04d}" for i in range(n_rows)],
            "date": pd.date_range("2026-07-01", periods=n_rows, freq="D").strftime("%Y-%m-%d"),
            "trip_hours": trip_hours,
            "distance_from_shore_km": distance,
            "crew": crew,
            "wave_height_m": wave,
            "water_temp_c": temp,
            "net_length_m": net_len,
            "boat": boats,
            "harbour": harbours,
            "catch_kg": catch_kg,
        }
    )


def test_compute_psi_identical_and_shifted_distributions() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(27.0, 1.5, size=300)
    assert compute_psi(ref, ref, bins=10) == pytest.approx(0.0, abs=1e-6)

    shifted = ref + 6.0
    psi_shifted = compute_psi(ref, shifted, bins=10)
    assert np.isfinite(psi_shifted)
    assert psi_shifted > 0.25


def test_compute_psi_handles_constant_series_and_nans() -> None:
    ref = np.array([1.0, 1.0, 1.0, np.nan, 1.0])
    same = np.array([1.0, 1.0, np.nan])
    diff = np.array([1.0, 2.0, 3.0])

    assert compute_psi(ref, same, bins=10) == 0.0
    assert compute_psi(ref, diff, bins=10) > 0.0


def test_compute_psi_report_identifies_most_drifted_feature() -> None:
    params = load_params("params.yaml")
    numeric_cols = list(params["features"]["numeric"])

    train_df = _make_synthetic_frame(n_rows=180, seed=1, temp_shift=0.0)
    later_df = _make_synthetic_frame(n_rows=180, seed=2, temp_shift=8.0)

    psi_scores, most_drifted = compute_psi_report(
        train_df, later_df, numeric_features=numeric_cols, bins=10
    )

    assert set(psi_scores.keys()) == set(numeric_cols)
    assert most_drifted == "water_temp_c"
    assert psi_scores["water_temp_c"] > 0.25


def test_compute_mae_by_group_identifies_worst_served_harbour() -> None:
    class ConstantPredictor:
        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            return np.full(len(frame), 100.0, dtype=float)

    df = pd.DataFrame(
        {
            "trip_hours": [5.0] * 6,
            "distance_from_shore_km": [10.0] * 6,
            "crew": [4] * 6,
            "wave_height_m": [1.0] * 6,
            "water_temp_c": [27.0] * 6,
            "net_length_m": [400] * 6,
            "boat": ["trawler"] * 6,
            "harbour": [
                "North Jetty",
                "North Jetty",
                "South Jetty",
                "South Jetty",
                "Lagoon",
                "Lagoon",
            ],
            "catch_kg": [110.0, 110.0, 125.0, 125.0, 160.0, 180.0],
        }
    )

    mae_by_group, worst_group = compute_mae_by_group(df, ConstantPredictor())
    assert mae_by_group == {
        "Lagoon": 70.0,
        "North Jetty": 10.0,
        "South Jetty": 25.0,
    }
    assert worst_group == "Lagoon"


def test_run_monitoring_end_to_end_and_retraining_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_df = _make_synthetic_frame(n_rows=90, seed=11, temp_shift=0.0)
    later_df = _make_synthetic_frame(n_rows=60, seed=22, temp_shift=7.0)

    train_csv = tmp_path / "train_cleaned.csv"
    later_csv = tmp_path / "later.csv"
    train_df.to_csv(train_csv, index=False)
    later_df.to_csv(later_csv, index=False)

    v1_path = tmp_path / "v1_model.joblib"
    train_v1(
        params_path="params.yaml",
        train_path=train_csv,
        raw_train_path=train_csv,
        output_model_path=v1_path,
        summary_path=tmp_path / "v1_summary.json",
        enable_mlflow=False,
    )

    # Create temporary findings files inside tmp_path to verify --update-findings logic.
    findings_root = tmp_path / "findings.yaml"
    findings_reports = tmp_path / "reports" / "findings.yaml"
    findings_reports.parent.mkdir(parents=True, exist_ok=True)
    seed_findings = {
        "group_id": "G019",
        "problem_id": "MP118",
        "monitoring": {
            "psi": {},
            "most_drifted_feature": None,
            "mae_by_group": {},
            "worst_served_group": None,
            "mae_v1_on_check": 143.7004,
            "mae_v2_on_check": 43.2835,
            "decision": "promote",
        },
    }
    findings_root.write_text(yaml.safe_dump(seed_findings, sort_keys=False), encoding="utf-8")
    findings_reports.write_text(yaml.safe_dump(seed_findings, sort_keys=False), encoding="utf-8")

    report_json = tmp_path / "reports" / "monitoring_report.json"
    monkeypatch.chdir(tmp_path)
    params_copy = tmp_path / "params.yaml"
    params_copy.write_text(
        Path(__file__).resolve().parent.parent.joinpath("params.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    report = run_monitoring(
        params_path=params_copy,
        train_path=train_csv,
        later_path=later_csv,
        v1_model_path=v1_path,
        report_path=report_json,
        update_findings=True,
        bins=10,
    )

    assert report["most_drifted_feature"] == "water_temp_c"
    assert report["retrain_recommended"] is True
    assert set(report["mae_by_group"].keys()) == {"North Jetty", "South Jetty", "Lagoon"}
    assert report["worst_served_group"] in {"North Jetty", "South Jetty", "Lagoon"}
    assert report_json.exists()

    trigger = evaluate_monitoring_trigger(findings_reports)
    assert trigger["monitoring_available"] is True
    assert trigger["retrain_recommended"] is True
    assert trigger["most_drifted_feature"] == "water_temp_c"
    assert trigger["worst_served_group"] == report["worst_served_group"]
