"""Chronological retraining pipeline (v2) and promotion logic for MP118."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

from mp118.train import (
    _register_mlflow_model,
    build_candidate_models,
    build_model_pipeline,
    compute_sha256,
    extract_features_and_target,
    get_feature_lists,
    load_params,
)

logger = logging.getLogger(__name__)


def chronological_split(
    later_df: pd.DataFrame,
    date_col: str = "date",
    split_ratio: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort later_df chronologically by date_col and split into retrain/check sets."""
    if later_df.empty:
        raise ValueError("later.csv dataset is empty.")
    if date_col not in later_df.columns:
        raise ValueError(f"Date column '{date_col}' not found in later.csv.")
    if not (0.0 < split_ratio < 1.0):
        raise ValueError(f"split_ratio must be between 0 and 1, got {split_ratio}.")

    df = later_df.copy()
    parsed_dates = pd.to_datetime(df[date_col], errors="raise")
    df["_sort_date"] = parsed_dates

    sort_cols = ["_sort_date"]
    if "record_id" in df.columns:
        sort_cols.append("record_id")

    df = df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)
    df = df.drop(columns=["_sort_date"])

    split_idx = int(len(df) * split_ratio)
    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError(
            f"Invalid split index {split_idx} for dataset of length {len(df)}."
        )

    retrain_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    check_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    return retrain_df, check_df


def compute_improvement(mae_v1: float, mae_v2: float) -> float:
    """Compute relative MAE improvement of v2 over v1: (MAE_v1 - MAE_v2) / MAE_v1."""
    if mae_v1 <= 0:
        raise ValueError(f"mae_v1 must be positive to compute improvement, got {mae_v1}.")
    return float((mae_v1 - mae_v2) / mae_v1)


def evaluate_promotion_rule(
    mae_v1: float,
    mae_v2: float,
    threshold: float = 0.15,
) -> tuple[float, bool, str]:
    """Return (improvement, promoted, decision) using the 15% promotion threshold."""
    improvement = compute_improvement(mae_v1, mae_v2)
    promoted = round(improvement, 12) >= threshold
    decision = "promote" if promoted else "keep"
    return improvement, promoted, decision


def evaluate_monitoring_trigger(
    monitoring_input: dict[str, Any] | str | Path | None = None,
    psi_threshold: float = 0.25,
) -> dict[str, Any]:
    """Consume Megha's monitoring output (dict, JSON, or findings.yaml) to assess drift."""
    if monitoring_input is None:
        return {
            "monitoring_available": False,
            "retrain_recommended": None,
            "reason": "No monitoring output provided yet (pending Megha's drift report).",
        }

    if isinstance(monitoring_input, (str, Path)):
        path = Path(monitoring_input)
        if not path.exists():
            raise FileNotFoundError(f"Monitoring report not found: {path}")
        if path.suffix.lower() in {".yaml", ".yml"}:
            with path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            data = loaded.get("monitoring", loaded)
        else:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
    else:
        data = dict(monitoring_input)

    psi_map = data.get("psi") or {}
    numeric_psi = {
        k: float(v) for k, v in psi_map.items() if v is not None
    }
    if not numeric_psi:
        return {
            "monitoring_available": False,
            "retrain_recommended": None,
            "reason": "Monitoring PSI values are not populated yet.",
        }

    most_drifted = max(numeric_psi, key=numeric_psi.get)
    max_psi = float(numeric_psi[most_drifted])
    retrain_recommended = max_psi >= psi_threshold

    return {
        "monitoring_available": True,
        "max_psi": round(max_psi, 6),
        "psi_threshold": psi_threshold,
        "most_drifted_feature": data.get("most_drifted_feature") or most_drifted,
        "worst_served_group": data.get("worst_served_group"),
        "retrain_recommended": retrain_recommended,
        "reason": (
            f"Significant drift detected on '{most_drifted}' (PSI={max_psi:.4f} >= {psi_threshold})."
            if retrain_recommended
            else f"Max PSI={max_psi:.4f} is below threshold {psi_threshold}."
        ),
    }


def _select_v2_estimator(
    params: dict[str, Any],
    v1_summary_path: Path,
) -> tuple[str, Any]:
    """Select the model family for v2, matching the winning v1 configuration if present."""
    candidates = build_candidate_models(params)
    chosen_name: str | None = None

    if v1_summary_path.exists():
        with v1_summary_path.open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
        candidate_name = summary.get("best_model_name")
        if candidate_name in candidates:
            chosen_name = str(candidate_name)

    if chosen_name is None:
        chosen_name = next(iter(candidates.keys()))

    return chosen_name, candidates[chosen_name]


def _log_mlflow_v2(
    params: dict[str, Any],
    model_name: str,
    mae_v1: float,
    mae_v2: float,
    improvement: float,
    decision: str,
    pipeline: Any,
    data_sha256: str | None,
) -> str | None:
    """Log v2 retraining metrics and artifact to MLflow if mlflow is installed."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        logger.warning("mlflow is not installed; skipping MLflow v2 logging.")
        return None

    mlflow_cfg = params.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "mp118-catch-prediction"))

    with mlflow.start_run(run_name=f"v2_{model_name}") as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("stage", "v2")
        mlflow.log_param("decision", decision)
        if data_sha256 is not None:
            mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_metric("mae_v1_on_check", float(mae_v1))
        mlflow.log_metric("mae_v2_on_check", float(mae_v2))
        mlflow.log_metric("improvement", float(improvement))

        try:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
            )
        except TypeError:
            mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")

        return str(run.info.run_id)


def retrain_v2(
    params_path: str | Path = "params.yaml",
    train_path: str | Path | None = None,
    later_path: str | Path | None = None,
    v1_model_path: str | Path | None = None,
    v2_model_path: str | Path | None = None,
    champion_model_path: str | Path | None = None,
    comparison_path: str | Path | None = None,
    monitoring_path: str | Path | None = None,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Run chronological 70:30 split on later.csv, train v2, and apply 15% promotion rule."""
    params = load_params(params_path)
    numeric_features, categorical_features, required_features, target = get_feature_lists(
        params
    )

    resolved_train_path = Path(train_path or params["data"]["cleaned_train_path"])
    if not resolved_train_path.exists():
        raise FileNotFoundError(
            f"Cleaned training dataset not found at '{resolved_train_path}'. "
            "Ensure Gowtham's cleaning pipeline has generated it first."
        )

    resolved_later_path = Path(later_path or params["data"]["later_path"])
    if not resolved_later_path.exists():
        raise FileNotFoundError(f"later.csv dataset not found at '{resolved_later_path}'.")

    resolved_v1_path = Path(v1_model_path or params["outputs"]["v1_model_path"])
    if not resolved_v1_path.exists():
        raise FileNotFoundError(
            f"v1 model artifact not found at '{resolved_v1_path}'. Run train.py first."
        )

    train_df = pd.read_csv(resolved_train_path)
    later_df = pd.read_csv(resolved_later_path)

    date_col = str(params["data"].get("date_column", "date"))
    split_ratio = float(params["retraining"].get("chronological_split_ratio", 0.7))
    threshold = float(params["retraining"].get("promotion_threshold", 0.15))

    later_retrain_df, later_check_df = chronological_split(
        later_df, date_col=date_col, split_ratio=split_ratio
    )

    # Combine cleaned train.csv with ONLY the first 70% of later.csv.
    v2_train_df = pd.concat([train_df, later_retrain_df], ignore_index=True)
    X_v2_train, y_v2_train = extract_features_and_target(
        v2_train_df, required_features, target
    )
    X_check, y_check = extract_features_and_target(
        later_check_df, required_features, target
    )

    v1_summary_path = Path(params["outputs"]["v1_summary_path"])
    model_name, estimator = _select_v2_estimator(params, v1_summary_path)
    v2_pipeline = build_model_pipeline(numeric_features, categorical_features, estimator)
    v2_pipeline.fit(X_v2_train, y_v2_train)

    resolved_v2_path = Path(v2_model_path or params["outputs"]["v2_model_path"])
    resolved_v2_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(v2_pipeline, resolved_v2_path)

    v1_pipeline = joblib.load(resolved_v1_path)
    preds_v1 = np.asarray(v1_pipeline.predict(X_check), dtype=float)
    preds_v2 = np.asarray(v2_pipeline.predict(X_check), dtype=float)

    mae_v1 = float(mean_absolute_error(y_check, preds_v1))
    mae_v2 = float(mean_absolute_error(y_check, preds_v2))

    improvement, promoted, decision = evaluate_promotion_rule(
        mae_v1=mae_v1, mae_v2=mae_v2, threshold=threshold
    )
    champion_version = "v2" if promoted else "v1"

    resolved_champion_path = Path(
        champion_model_path or params["outputs"]["champion_model_path"]
    )
    resolved_champion_path.parent.mkdir(parents=True, exist_ok=True)
    winning_artifact = resolved_v2_path if promoted else resolved_v1_path
    shutil.copy2(winning_artifact, resolved_champion_path)

    raw_train_path = Path(params["data"]["raw_train_path"])
    data_sha256 = compute_sha256(raw_train_path) if raw_train_path.exists() else None

    v2_run_id = None
    v2_registered_version = None
    if enable_mlflow:
        v2_run_id = _log_mlflow_v2(
            params=params,
            model_name=model_name,
            mae_v1=mae_v1,
            mae_v2=mae_v2,
            improvement=improvement,
            decision=decision,
            pipeline=v2_pipeline,
            data_sha256=data_sha256,
        )
        if v2_run_id is not None:
            v2_registered_version = _register_mlflow_model(
                params=params,
                run_id=v2_run_id,
                set_champion_alias=promoted,
            )

    monitoring_trigger = evaluate_monitoring_trigger(monitoring_path)
    mlflow_cfg = params.get("mlflow", {})

    report = {
        "model_name": model_name,
        "later_total_rows": int(len(later_df)),
        "later_retrain_rows": int(len(later_retrain_df)),
        "later_check_rows": int(len(later_check_df)),
        "retrain_end_date": str(later_retrain_df[date_col].iloc[-1]),
        "check_start_date": str(later_check_df[date_col].iloc[0]),
        "check_end_date": str(later_check_df[date_col].iloc[-1]),
        "v1_mae_on_check": round(mae_v1, 4),
        "v2_mae_on_check": round(mae_v2, 4),
        "improvement": round(improvement, 6),
        "improvement_pct": round(improvement * 100.0, 2),
        "promotion_threshold": threshold,
        "promoted": promoted,
        "decision": decision,
        "champion_version": champion_version,
        "champion_model_path": str(resolved_champion_path),
        "v2_model_path": str(resolved_v2_path),
        "v2_run_id": v2_run_id,
        "registered_model_name": mlflow_cfg.get("registered_model_name"),
        "v2_registered_version": v2_registered_version,
        "data_sha256": data_sha256,
        "monitoring_trigger": monitoring_trigger,
    }

    resolved_comparison_path = Path(
        comparison_path or params["outputs"]["model_comparison_path"]
    )
    resolved_comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_comparison_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain v2 model and evaluate promotion.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--train-path", default=None, help="Override cleaned train CSV path")
    parser.add_argument("--later-path", default=None, help="Override later.csv path")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()

    report = retrain_v2(
        params_path=args.params,
        train_path=args.train_path,
        later_path=args.later_path,
        enable_mlflow=not args.no_mlflow,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
