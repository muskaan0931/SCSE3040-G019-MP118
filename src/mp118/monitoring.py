"""Drift monitoring (10-bin PSI) and harbour-wise MAE evaluation for MP118."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error

from mp118.model_validation import load_champion_model, predict_records
from mp118.train import get_feature_lists, load_params

logger = logging.getLogger(__name__)


def compute_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays.

    Uses quantile bin edges fitted on ``expected`` (with outer bounds extended to
    ``-inf`` and ``+inf`` so out-of-range values in ``actual`` are counted in the
    tail bins) and clips bin proportions by ``eps`` for numerical stability.
    """
    if bins < 2:
        raise ValueError(f"bins must be at least 2, got {bins}.")

    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]

    if exp_arr.size == 0:
        raise ValueError("Reference (expected) series is empty after dropping NaNs.")
    if act_arr.size == 0:
        raise ValueError("Current (actual) series is empty after dropping NaNs.")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))

    if edges.size < 2:
        const_val = float(exp_arr[0])
        if np.all(act_arr == const_val):
            return 0.0
        delta = max(abs(const_val) * 1e-9, 1e-9)
        edges = np.array([-np.inf, const_val - delta, const_val + delta, np.inf], dtype=float)
    else:
        edges = edges.astype(float)
        edges[0] = -np.inf
        edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = np.clip(exp_counts / exp_arr.size, eps, None)
    act_pct = np.clip(act_counts / act_arr.size, eps, None)

    psi_value = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi_value)


def compute_psi_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: Sequence[str],
    bins: int = 10,
) -> tuple[dict[str, float], str]:
    """Compute 10-bin PSI for every numeric feature and identify the most drifted one."""
    features = list(numeric_features)
    if not features:
        raise ValueError("numeric_features must not be empty.")

    missing_ref = [col for col in features if col not in reference_df.columns]
    if missing_ref:
        raise ValueError(f"Missing numeric columns in reference DataFrame: {missing_ref}")

    missing_cur = [col for col in features if col not in current_df.columns]
    if missing_cur:
        raise ValueError(f"Missing numeric columns in current DataFrame: {missing_cur}")

    psi_scores: dict[str, float] = {}
    for col in features:
        psi_val = compute_psi(reference_df[col], current_df[col], bins=bins)
        psi_scores[col] = round(psi_val, 6)

    most_drifted = max(psi_scores, key=psi_scores.get)
    return psi_scores, most_drifted


def compute_mae_by_group(
    df: pd.DataFrame,
    model: Any,
    group_col: str = "harbour",
    target_col: str = "catch_kg",
) -> tuple[dict[str, float], str]:
    """Evaluate a trained model's MAE separately for each category of ``group_col``."""
    if df.empty:
        raise ValueError("Evaluation DataFrame is empty.")
    if group_col not in df.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if df[target_col].isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values.")

    preds = np.asarray(predict_records(model, df), dtype=float)
    y_true = df[target_col].to_numpy(dtype=float)
    groups = df[group_col].astype(str)

    mae_by_group: dict[str, float] = {}
    for group_name in sorted(groups.unique()):
        mask = groups == group_name
        group_mae = float(mean_absolute_error(y_true[mask], preds[mask]))
        mae_by_group[group_name] = round(group_mae, 4)

    worst_served_group = max(mae_by_group, key=mae_by_group.get)
    return mae_by_group, worst_served_group


def update_findings_yaml(
    report: dict[str, Any],
    findings_paths: Sequence[str | Path] = ("findings.yaml", "reports/findings.yaml"),
) -> list[str]:
    """Populate monitoring fields in findings.yaml files from a monitoring report."""
    updated_paths: list[str] = []
    for raw_path in findings_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

        monitoring_section = dict(data.get("monitoring") or {})
        monitoring_section["psi"] = dict(report["psi"])
        monitoring_section["most_drifted_feature"] = report["most_drifted_feature"]
        monitoring_section["mae_by_group"] = dict(report["mae_by_group"])
        monitoring_section["worst_served_group"] = report["worst_served_group"]
        data["monitoring"] = monitoring_section

        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=False)
        updated_paths.append(str(path))

    return updated_paths


def run_monitoring(
    params_path: str | Path = "params.yaml",
    train_path: str | Path | None = None,
    later_path: str | Path | None = None,
    v1_model_path: str | Path | None = None,
    report_path: str | Path | None = "reports/monitoring_report.json",
    update_findings: bool = False,
    bins: int = 10,
    psi_threshold: float = 0.25,
) -> dict[str, Any]:
    """Run PSI feature drift and v1 harbour-wise MAE monitoring on later.csv."""
    params = load_params(params_path)
    numeric_features, _, _, target = get_feature_lists(params)

    resolved_train = Path(train_path or params["data"]["cleaned_train_path"])
    if not resolved_train.exists():
        raise FileNotFoundError(
            f"Cleaned training dataset not found at '{resolved_train}'."
        )

    resolved_later = Path(later_path or params["data"]["later_path"])
    if not resolved_later.exists():
        raise FileNotFoundError(
            f"Incoming dataset later.csv not found at '{resolved_later}'."
        )

    resolved_v1 = Path(v1_model_path or params["outputs"]["v1_model_path"])
    v1_model = load_champion_model(resolved_v1)

    train_df = pd.read_csv(resolved_train)
    later_df = pd.read_csv(resolved_later)

    psi_scores, most_drifted = compute_psi_report(
        reference_df=train_df,
        current_df=later_df,
        numeric_features=numeric_features,
        bins=bins,
    )
    mae_by_group, worst_group = compute_mae_by_group(
        df=later_df,
        model=v1_model,
        group_col="harbour",
        target_col=target,
    )

    max_psi = float(psi_scores[most_drifted])
    report: dict[str, Any] = {
        "bins": int(bins),
        "reference_rows": int(len(train_df)),
        "current_rows": int(len(later_df)),
        "psi": psi_scores,
        "most_drifted_feature": most_drifted,
        "max_psi": max_psi,
        "psi_threshold": float(psi_threshold),
        "retrain_recommended": max_psi >= psi_threshold,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
    }

    if report_path is not None:
        out_path = Path(report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    if update_findings:
        report["updated_findings_files"] = update_findings_yaml(report)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute 10-bin PSI drift and v1 harbour-wise MAE on later.csv."
    )
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--train-path", default=None, help="Override cleaned train CSV path")
    parser.add_argument("--later-path", default=None, help="Override later.csv path")
    parser.add_argument("--v1-model-path", default=None, help="Override v1 model path")
    parser.add_argument(
        "--report-path",
        default="reports/monitoring_report.json",
        help="Path to write JSON monitoring report",
    )
    parser.add_argument("--bins", type=int, default=10, help="Number of PSI bins")
    parser.add_argument(
        "--psi-threshold",
        type=float,
        default=0.25,
        help="PSI threshold above which retraining is recommended",
    )
    parser.add_argument(
        "--update-findings",
        action="store_true",
        help="Update findings.yaml and reports/findings.yaml with monitoring results",
    )
    args = parser.parse_args()

    report = run_monitoring(
        params_path=args.params,
        train_path=args.train_path,
        later_path=args.later_path,
        v1_model_path=args.v1_model_path,
        report_path=args.report_path,
        update_findings=args.update_findings,
        bins=args.bins,
        psi_threshold=args.psi_threshold,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
