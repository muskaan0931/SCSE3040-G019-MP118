"""Data validation and quality inspection module for MP118.

Implements reproducible detection and verification for all seven data-quality
issues as defined in the SCSE3040 MLOps Student Handbook.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def check_data_leakage(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str = "catch_kg",
) -> dict[str, Any]:
    """Detect columns present in train but absent from holdout that leak the target.

    A leaking column is only filled after the event and correlates almost
    perfectly with the target.
    """
    train_cols = set(train_df.columns)
    holdout_cols = set(holdout_df.columns)
    candidate_leaks = train_cols - holdout_cols - {target_col}

    leaking_col = None
    max_corr = 0.0

    for col in candidate_leaks:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            corr = float(train_df[[col, target_col]].corr().iloc[0, 1])
            if abs(corr) > 0.95 and abs(corr) > max_corr:
                max_corr = abs(corr)
                leaking_col = col

    return {
        "present": leaking_col is not None,
        "column": leaking_col,
        "correlation": round(max_corr, 6) if leaking_col else None,
    }


def check_unit_mixup(
    df: pd.DataFrame,
    group_col: str = "harbour",
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Detect whether one harbour recorded a numeric column in an inconsistent unit.

    Checks if any harbour group's mean or median differs by a factor of ~10, 12, 60, 100, or 1000.
    """
    if numeric_cols is None:
        numeric_cols = [
            "trip_hours",
            "distance_from_shore_km",
            "crew",
            "wave_height_m",
            "water_temp_c",
            "net_length_m",
        ]

    for col in numeric_cols:
        if col not in df.columns:
            continue
        # Exclude extreme sentinel values during unit ratio checks
        clean_s = df[df[col] < 500] if col == "water_temp_c" else df
        group_means = clean_s.groupby(group_col)[col].mean()
        if len(group_means) < 2:
            continue
        overall_median = group_means.median()
        for grp, m in group_means.items():
            ratio = m / (overall_median + 1e-9)
            for factor in [10, 12, 60, 100, 1000]:
                if 0.8 * factor <= ratio <= 1.2 * factor:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": factor,
                    }
                elif 0.8 / factor <= ratio <= 1.2 / factor:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": factor,
                    }

    return {
        "present": False,
        "column": None,
        "group_value": None,
        "factor": None,
    }


def check_sentinel_values(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    sentinel_candidates: list[float] | None = None,
) -> dict[str, Any]:
    """Detect impossible sentinel numbers typed instead of blank readings.

    Checks for common sentinel codes like 999, -999, 9999, -1, etc.
    """
    if numeric_cols is None:
        numeric_cols = [
            "trip_hours",
            "distance_from_shore_km",
            "crew",
            "wave_height_m",
            "water_temp_c",
            "net_length_m",
        ]
    if sentinel_candidates is None:
        sentinel_candidates = [999.0, 9999.0, -999.0, -1.0]

    for col in numeric_cols:
        if col not in df.columns:
            continue
        val_counts = df[col].value_counts()
        for cand in sentinel_candidates:
            if cand in val_counts:
                count = int(val_counts[cand])
                if count >= 5:  # repeated sentinel pattern
                    return {
                        "present": True,
                        "column": col,
                        "value": float(cand),
                        "count": count,
                    }

    return {
        "present": False,
        "column": None,
        "value": None,
        "count": None,
    }


def check_duplicate_rows(df: pd.DataFrame) -> dict[str, Any]:
    """Detect exact duplicate rows in dataset."""
    extra_copies = int(df.duplicated().sum())
    return {
        "present": extra_copies > 0,
        "count": extra_copies if extra_copies > 0 else None,
    }


def check_stuck_sensor(
    df: pd.DataFrame,
    date_col: str = "date",
    numeric_cols: list[str] | None = None,
    min_run_days: int = 5,
) -> dict[str, Any]:
    """Detect a stuck sensor device sending the same constant reading for many days."""
    if numeric_cols is None:
        numeric_cols = [
            "wave_height_m",
            "water_temp_c",
            "distance_from_shore_km",
            "trip_hours",
        ]

    df_sorted = df.sort_values([date_col]).copy()

    for col in numeric_cols:
        if col not in df_sorted.columns:
            continue
        # Identify consecutive runs of identical values
        is_same = df_sorted[col] == df_sorted[col].shift(1)
        run_ids = (~is_same).cumsum()

        for _, grp in df_sorted.groupby(run_ids):
            unique_dates = grp[date_col].nunique()
            if unique_dates >= min_run_days and len(grp) >= 15:
                # Confirm reading is constant
                if grp[col].nunique() == 1:
                    return {
                        "present": True,
                        "column": col,
                        "start_date": str(grp[date_col].min()),
                        "end_date": str(grp[date_col].max()),
                        "value": float(grp[col].iloc[0]),
                        "run_length": len(grp),
                    }

    return {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
    }


def check_target_typos(
    df: pd.DataFrame,
    target_col: str = "catch_kg",
) -> dict[str, Any]:
    """Detect target values typed with an extra zero (~10x too big) sitting far above the rest."""
    if target_col not in df.columns:
        return {"present": False, "count": None}

    y = df[target_col].dropna().sort_values().to_numpy()
    if len(y) < 10:
        return {"present": False, "count": None}

    p95 = np.percentile(y, 95)
    # A 10x typo sits at > 5 * p95 with a wide empty gap
    typos = y[y > 5 * p95]
    if len(typos) > 0 and len(typos) <= 10:
        return {
            "present": True,
            "count": int(len(typos)),
        }

    return {
        "present": False,
        "count": None,
    }


def check_spelling_variants(
    df: pd.DataFrame,
    categorical_cols: list[str] | None = None,
    clean_reference_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Detect categorical columns with inconsistent spelling, punctuation, or case variants."""
    from mp118.preprocessing import normalize_boat_spelling

    if categorical_cols is None:
        categorical_cols = ["boat", "harbour"]

    for col in categorical_cols:
        if col not in df.columns:
            continue
        raw_levels = df[col].dropna().astype(str).unique()
        if col == "boat":
            normalized_levels = set(df[col].dropna().apply(normalize_boat_spelling))
        else:
            normalized_levels = set(df[col].dropna().astype(str).str.strip().str.lower())

        if len(raw_levels) > len(normalized_levels):
            true_levels = len(normalized_levels)
            if clean_reference_df is not None and col in clean_reference_df.columns:
                true_levels = clean_reference_df[col].dropna().nunique()
            return {
                "present": True,
                "column": col,
                "raw_levels_count": len(raw_levels),
                "true_levels": int(true_levels),
            }

    return {
        "present": False,
        "column": None,
        "true_levels": None,
    }


def run_all_checks(
    train_path: str | Path = "data/raw/train.csv",
    holdout_path: str | Path = "data/raw/holdout_features.csv",
    later_path: str | Path | None = "data/raw/later.csv",
) -> dict[str, Any]:
    """Execute all seven data-quality investigations on the raw datasets."""
    df_train = pd.read_csv(train_path)
    df_holdout = pd.read_csv(holdout_path)
    df_later = pd.read_csv(later_path) if later_path and Path(later_path).exists() else None

    report = {
        "leaking_column": check_data_leakage(df_train, df_holdout),
        "unit_mixup": check_unit_mixup(df_train),
        "sentinel_value": check_sentinel_values(df_train),
        "duplicate_rows": check_duplicate_rows(df_train),
        "stuck_sensor": check_stuck_sensor(df_train),
        "target_typos": check_target_typos(df_train),
        "spelling_variants": check_spelling_variants(df_train, clean_reference_df=df_later),
    }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7 data quality checks.")
    parser.add_argument("--train-path", default="data/raw/train.csv")
    parser.add_argument("--holdout-path", default="data/raw/holdout_features.csv")
    parser.add_argument("--later-path", default="data/raw/later.csv")
    args = parser.parse_args()

    results = run_all_checks(
        train_path=args.train_path,
        holdout_path=args.holdout_path,
        later_path=args.later_path,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
