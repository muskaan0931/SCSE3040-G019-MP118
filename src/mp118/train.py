"""Initial model training pipeline (v1) for MP118 Fishing Boat Catch Prediction."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


def load_params(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Load pipeline configuration from params.yaml using yaml.safe_load."""
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    if not isinstance(params, dict):
        raise ValueError(f"Invalid YAML structure in {path}: expected a mapping.")
    return params


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found for SHA-256 calculation: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_feature_lists(
    params: dict[str, Any],
) -> tuple[list[str], list[str], list[str], str]:
    """Extract numeric, categorical, combined permitted features, and target name."""
    features_cfg = params["features"]
    numeric = list(features_cfg["numeric"])
    categorical = list(features_cfg["categorical"])
    all_features = numeric + categorical
    target = str(params["project"]["target"])
    return numeric, categorical, all_features, target


def validate_training_dataframe(
    df: pd.DataFrame,
    required_features: list[str],
    target: str,
) -> None:
    """Validate that required features and target are present and usable."""
    if df.empty:
        raise ValueError("Training dataset is empty.")
    missing = [col for col in [*required_features, target] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in training data: {missing}")
    if df[target].isna().any():
        raise ValueError(f"Target column '{target}' contains missing values.")
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"Target column '{target}' must be numeric.")


def extract_features_and_target(
    df: pd.DataFrame,
    required_features: list[str],
    target: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select only the eight permitted input features and the target column."""
    validate_training_dataframe(df, required_features, target)
    X = df[required_features].copy()
    y = df[target].astype(float).copy()
    return X, y


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def build_candidate_models(params: dict[str, Any]) -> dict[str, Any]:
    """Instantiate at least three regression model configurations from params."""
    models_cfg = params["training"]["models"]
    seed = int(params["training"].get("random_state", 42))

    rf_cfg = dict(models_cfg.get("random_forest", {}))
    rf_cfg.setdefault("random_state", seed)

    et_cfg = dict(models_cfg.get("extra_trees", {}))
    et_cfg.setdefault("random_state", seed)

    hgb_cfg = dict(models_cfg.get("hist_gradient_boosting", {}))
    hgb_cfg.setdefault("random_state", seed)

    return {
        "random_forest": RandomForestRegressor(**rf_cfg),
        "extra_trees": ExtraTreesRegressor(**et_cfg),
        "hist_gradient_boosting": HistGradientBoostingRegressor(**hgb_cfg),
    }


def build_model_pipeline(
    numeric_features: list[str],
    categorical_features: list[str],
    estimator: Any,
) -> Pipeline:
    """Combine preprocessing and regressor into a single reproducible Pipeline."""
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def _log_mlflow_run(
    params: dict[str, Any],
    model_name: str,
    estimator_params: dict[str, Any],
    val_mae: float,
    pipeline: Pipeline,
    data_sha256: str | None,
    stage: str = "v1",
) -> str | None:
    """Log a training run to MLflow if mlflow is installed; return run_id or None."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        logger.warning("mlflow is not installed; skipping MLflow run logging.")
        return None

    mlflow_cfg = params.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "mp118-catch-prediction")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{stage}_{model_name}") as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("stage", stage)
        if data_sha256 is not None:
            mlflow.log_param("data_sha256", data_sha256)
        for key, value in estimator_params.items():
            mlflow.log_param(f"model_{key}", value)
        mlflow.log_metric("mae_val", float(val_mae))

        try:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
            )
        except TypeError:
            mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")

        return str(run.info.run_id)


def _register_mlflow_model(
    params: dict[str, Any],
    run_id: str | None,
    set_champion_alias: bool = False,
) -> str | None:
    """Register a logged run's model in MLflow Model Registry and optionally set @champion."""
    if run_id is None:
        return None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning("mlflow is not installed; skipping model registration.")
        return None

    mlflow_cfg = params.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    registered_name = mlflow_cfg.get("registered_model_name", "mp118-catch-predictor")

    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=registered_name)
    version = str(mv.version)

    if set_champion_alias:
        client = MlflowClient(tracking_uri=tracking_uri)
        client.set_registered_model_alias(registered_name, "champion", version)

    return version


def load_registered_champion(
    params_path: str | Path = "params.yaml",
    alias: str = "champion",
) -> Any:
    """Load the registered champion model from MLflow Model Registry by alias."""
    import mlflow.sklearn

    params = load_params(params_path)
    mlflow_cfg = params.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    registered_name = mlflow_cfg.get("registered_model_name", "mp118-catch-predictor")

    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{registered_name}@{alias}")


def train_v1(
    params_path: str | Path = "params.yaml",
    train_path: str | Path | None = None,
    raw_train_path: str | Path | None = None,
    output_model_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Train and evaluate v1 candidate models, select the best by MAE, and save artifact."""
    params = load_params(params_path)
    numeric_features, categorical_features, required_features, target = get_feature_lists(
        params
    )

    resolved_train_path = Path(train_path or params["data"]["cleaned_train_path"])
    if not resolved_train_path.exists():
        raise FileNotFoundError(
            f"Cleaned training dataset not found at '{resolved_train_path}'. "
            "Ensure Gowtham's data-cleaning pipeline has generated the cleaned dataset "
            "or pass --train-path explicitly."
        )

    resolved_raw_path = Path(raw_train_path or params["data"]["raw_train_path"])
    data_sha256 = (
        compute_sha256(resolved_raw_path) if resolved_raw_path.exists() else None
    )

    df = pd.read_csv(resolved_train_path)
    X, y = extract_features_and_target(df, required_features, target)

    val_size = float(params["training"].get("validation_size", 0.2))
    seed = int(params["training"].get("random_state", 42))
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=seed
    )

    candidates = build_candidate_models(params)
    results: list[dict[str, Any]] = []

    best_name: str | None = None
    best_mae = float("inf")
    best_estimator: Any = None
    best_run_id: str | None = None

    for name, estimator in candidates.items():
        pipeline = build_model_pipeline(numeric_features, categorical_features, estimator)
        pipeline.fit(X_train, y_train)
        preds = np.asarray(pipeline.predict(X_val), dtype=float)
        val_mae = float(mean_absolute_error(y_val, preds))

        run_id = None
        if enable_mlflow:
            run_id = _log_mlflow_run(
                params=params,
                model_name=name,
                estimator_params=estimator.get_params(),
                val_mae=val_mae,
                pipeline=pipeline,
                data_sha256=data_sha256,
                stage="v1",
            )

        results.append(
            {
                "model_name": name,
                "val_mae": round(val_mae, 4),
                "run_id": run_id,
                "params": estimator.get_params(),
            }
        )

        if val_mae < best_mae:
            best_mae = val_mae
            best_name = name
            best_estimator = clone(estimator)
            best_run_id = run_id

    if best_name is None or best_estimator is None:
        raise RuntimeError("No candidate models were evaluated.")

    # Refit the selected best configuration on the full cleaned training dataset.
    final_v1_pipeline = build_model_pipeline(
        numeric_features, categorical_features, best_estimator
    )
    final_v1_pipeline.fit(X, y)

    resolved_model_path = Path(output_model_path or params["outputs"]["v1_model_path"])
    resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_v1_pipeline, resolved_model_path)

    registered_version = None
    if enable_mlflow and best_run_id is not None:
        registered_version = _register_mlflow_model(
            params=params,
            run_id=best_run_id,
            set_champion_alias=True,
        )

    mlflow_cfg = params.get("mlflow", {})
    summary = {
        "version": "v1",
        "best_model_name": best_name,
        "best_val_mae": round(best_mae, 4),
        "best_run_id": best_run_id,
        "experiment_name": mlflow_cfg.get("experiment_name"),
        "registered_model_name": mlflow_cfg.get("registered_model_name"),
        "registered_version": registered_version,
        "data_sha256": data_sha256,
        "train_rows": int(len(df)),
        "feature_names": required_features,
        "v1_model_path": str(resolved_model_path),
        "candidates": results,
    }

    resolved_summary_path = Path(
        summary_path or params["outputs"]["v1_summary_path"]
    )
    resolved_summary_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v1 catch prediction models.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument(
        "--train-path",
        default=None,
        help="Optional override path to cleaned training CSV",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow logging",
    )
    args = parser.parse_args()

    summary = train_v1(
        params_path=args.params,
        train_path=args.train_path,
        enable_mlflow=not args.no_mlflow,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
