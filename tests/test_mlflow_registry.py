"""Tests for MLflow experiment tracking, model registry, @champion alias, and monitoring integration."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from mp118.model_validation import REQUIRED_FEATURES
from mp118.retraining import evaluate_monitoring_trigger, retrain_v2
from mp118.train import load_params, load_registered_champion, train_v1


def _make_df(start_date: str, n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_rows, freq="D").strftime("%Y-%m-%d")
    trip_hours = rng.uniform(2.0, 10.0, size=n_rows)
    crew = rng.integers(2, 10, size=n_rows)
    catch_kg = 100.0 + 20.0 * trip_hours + 15.0 * crew + rng.normal(0.0, 5.0, size=n_rows)
    return pd.DataFrame(
        {
            "record_id": [f"R{seed}_{i:04d}" for i in range(n_rows)],
            "date": dates,
            "trip_hours": trip_hours,
            "distance_from_shore_km": rng.uniform(2.0, 40.0, size=n_rows),
            "crew": crew,
            "wave_height_m": rng.uniform(0.3, 2.0, size=n_rows),
            "water_temp_c": rng.uniform(25.0, 30.0, size=n_rows),
            "net_length_m": rng.integers(150, 700, size=n_rows),
            "boat": rng.choice(["country_boat", "motorised", "trawler"], size=n_rows),
            "harbour": rng.choice(["North Jetty", "South Jetty", "Lagoon"], size=n_rows),
            "catch_kg": catch_kg,
        }
    )


def test_mlflow_tracking_registration_and_champion_alias(tmp_path: Path) -> None:
    params = load_params("params.yaml")
    db_path = tmp_path / "mlflow.db"
    params["mlflow"]["tracking_uri"] = f"sqlite:///{db_path}"
    params["mlflow"]["experiment_name"] = "mp118-test-exp"
    params["mlflow"]["registered_model_name"] = "mp118-test-model"

    test_params_path = tmp_path / "params.yaml"
    with test_params_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(params, fh)

    train_csv = tmp_path / "train.csv"
    later_csv = tmp_path / "later.csv"
    _make_df("2026-01-01", 60, seed=11).to_csv(train_csv, index=False)
    _make_df("2026-07-01", 50, seed=22).to_csv(later_csv, index=False)

    v1_path = tmp_path / "v1_model.joblib"
    v2_path = tmp_path / "v2_model.joblib"
    champ_path = tmp_path / "model.joblib"
    v1_summary_path = tmp_path / "v1_summary.json"
    comp_path = tmp_path / "model_comparison.json"

    v1_summary = train_v1(
        params_path=test_params_path,
        train_path=train_csv,
        raw_train_path=train_csv,
        output_model_path=v1_path,
        summary_path=v1_summary_path,
        enable_mlflow=True,
    )

    assert v1_summary["best_run_id"] is not None
    assert v1_summary["registered_version"] == "1"

    client = MlflowClient(tracking_uri=f"sqlite:///{db_path}")
    exp = client.get_experiment_by_name("mp118-test-exp")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) >= 3
    for run in runs:
        assert "data_sha256" in run.data.params
        assert "mae_val" in run.data.metrics

    champ_v1 = client.get_model_version_by_alias("mp118-test-model", "champion")
    assert str(champ_v1.version) == "1"

    # Reproducible loading via @champion alias
    loaded_model = load_registered_champion(params_path=test_params_path, alias="champion")
    sample_df = _make_df("2026-09-01", 3, seed=33)[list(REQUIRED_FEATURES)]
    preds = loaded_model.predict(sample_df)
    assert len(preds) == 3

    # Retrain v2 and verify version 2 is registered
    retrain_report = retrain_v2(
        params_path=test_params_path,
        train_path=train_csv,
        later_path=later_csv,
        v1_model_path=v1_path,
        v2_model_path=v2_path,
        champion_model_path=champ_path,
        comparison_path=comp_path,
        enable_mlflow=True,
    )
    assert retrain_report["v2_run_id"] is not None
    assert retrain_report["v2_registered_version"] == "2"

    versions = client.search_model_versions("name='mp118-test-model'")
    assert len(versions) >= 2

    champ_after = client.get_model_version_by_alias("mp118-test-model", "champion")
    expected_version = "2" if retrain_report["promoted"] else "1"
    assert str(champ_after.version) == expected_version

    # Reset tracking URI so global MLflow state is clean
    mlflow.set_tracking_uri("sqlite:///mlflow.db")


def test_evaluate_monitoring_trigger_handles_drift_and_missing(tmp_path: Path) -> None:
    missing_res = evaluate_monitoring_trigger(None)
    assert missing_res["monitoring_available"] is False
    assert missing_res["retrain_recommended"] is None

    findings_file = tmp_path / "findings.yaml"
    findings_file.write_text(
        yaml.safe_dump(
            {
                "monitoring": {
                    "psi": {
                        "trip_hours": 0.05,
                        "water_temp_c": 0.34,
                    },
                    "most_drifted_feature": "water_temp_c",
                    "worst_served_group": "Lagoon",
                }
            }
        ),
        encoding="utf-8",
    )
    res = evaluate_monitoring_trigger(findings_file, psi_threshold=0.25)
    assert res["monitoring_available"] is True
    assert res["retrain_recommended"] is True
    assert res["most_drifted_feature"] == "water_temp_c"
    assert res["worst_served_group"] == "Lagoon"
