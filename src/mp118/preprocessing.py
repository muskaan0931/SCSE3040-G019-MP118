"""Data preprocessing and cleaning pipeline for MP118.

Implements reproducible data cleaning addressing the seven data-quality issues:
- Deduplication of duplicate rows
- Imputation of sentinel values (water_temp_c == 999.0)
- Correction of stuck sensor periods (wave_height_m == 0.3 during March 2026)
- Normalization of categorical spelling variants (boat column)
- Exclusion of leaking column (kg_sold_at_auction)
- Consistent schema export to data/processed/train_cleaned.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Canonical categories matching later.csv and holdout_features.csv
CANONICAL_BOAT_CATEGORIES = ["trawler", "country_boat", "motorised"]


def normalize_boat_spelling(value: Any) -> str:
    """Normalize spelling variants of boat types to canonical levels."""
    if pd.isna(value):
        return "country_boat"
    s = str(value).strip().lower().replace(" ", "_").replace(".", "")
    if s.startswith("tra") or "trawler" in s:
        return "trawler"
    elif s.startswith("mot") or "motorised" in s or "motorized" in s:
        return "motorised"
    elif s.startswith("cou") or "country" in s:
        return "country_boat"
    return "country_boat"


def clean_dataset(
    df: pd.DataFrame,
    is_train: bool = True,
    impute_medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Clean dataset by handling duplicates, sentinels, stuck sensors, and text variants.

    Args:
        df: Input raw DataFrame.
        is_train: If True, drops duplicate rows and computes imputation medians.
        impute_medians: Optional dictionary of pre-computed medians to apply.

    Returns:
        Tuple of (cleaned DataFrame, dictionary of applied medians).
    """
    cleaned = df.copy()

    # 1. Deduplication (for training data)
    if is_train:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 2. Exclude data leakage column if present
    if "kg_sold_at_auction" in cleaned.columns:
        cleaned = cleaned.drop(columns=["kg_sold_at_auction"])

    # 3. Categorical spelling normalization
    if "boat" in cleaned.columns:
        cleaned["boat"] = cleaned["boat"].apply(normalize_boat_spelling)
        cleaned["boat"] = cleaned["boat"].astype("category")

    if "harbour" in cleaned.columns:
        cleaned["harbour"] = cleaned["harbour"].astype(str).str.strip().astype("category")

    # 4. Compute valid medians if training
    computed_medians = dict(impute_medians or {})
    if is_train:
        # Water temp median excluding sentinel 999.0
        if "water_temp_c" in cleaned.columns:
            valid_temp = cleaned.loc[cleaned["water_temp_c"] < 500, "water_temp_c"]
            computed_medians["water_temp_c"] = float(valid_temp.median()) if not valid_temp.empty else 27.0

        # Wave height median excluding stuck sensor period (2026-03-03 to 2026-03-20)
        if "wave_height_m" in cleaned.columns:
            if "date" in cleaned.columns:
                non_stuck = cleaned.loc[
                    ~((cleaned["date"] >= "2026-03-03") & (cleaned["date"] <= "2026-03-20") & (cleaned["wave_height_m"] == 0.3)),
                    "wave_height_m",
                ]
                computed_medians["wave_height_m"] = float(non_stuck.median()) if not non_stuck.empty else 1.4
            else:
                computed_medians["wave_height_m"] = float(cleaned["wave_height_m"].median())

    # 5. Handle Sentinel Value (water_temp_c == 999.0)
    if "water_temp_c" in cleaned.columns:
        temp_median = computed_medians.get("water_temp_c", 27.0)
        cleaned.loc[cleaned["water_temp_c"] >= 500, "water_temp_c"] = temp_median

    # 6. Handle Stuck Sensor (wave_height_m stuck at 0.3 during March 2026)
    if "wave_height_m" in cleaned.columns and "date" in cleaned.columns:
        wave_median = computed_medians.get("wave_height_m", 1.4)
        stuck_mask = (
            (cleaned["date"] >= "2026-03-03")
            & (cleaned["date"] <= "2026-03-20")
            & (cleaned["wave_height_m"] == 0.3)
        )
        cleaned.loc[stuck_mask, "wave_height_m"] = wave_median

    return cleaned, computed_medians


def process_and_save_data(
    raw_path: str | Path = "data/raw/train.csv",
    output_path: str | Path = "data/processed/train_cleaned.csv",
    params_path: str | Path = "params.yaml",
) -> pd.DataFrame:
    """Load raw training data, clean it, and save to data/processed/train_cleaned.csv."""
    raw_file = Path(raw_path)
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw data file not found: {raw_file}")

    df_raw = pd.read_csv(raw_file)
    logger.info(f"Loaded raw dataset from {raw_file} with shape {df_raw.shape}")

    df_cleaned, medians = clean_dataset(df_raw, is_train=True)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(out_file, index=False)
    logger.info(f"Saved cleaned dataset to {out_file} with shape {df_cleaned.shape}")
    print(f"Cleaned dataset successfully created at {out_file} with shape {df_cleaned.shape}")

    return df_cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and clean MP118 dataset.")
    parser.add_argument("--raw-path", default="data/raw/train.csv", help="Path to raw training CSV")
    parser.add_argument(
        "--output-path",
        default="data/processed/train_cleaned.csv",
        help="Path to save cleaned training CSV",
    )
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    process_and_save_data(
        raw_path=args.raw_path,
        output_path=args.output_path,
        params_path=args.params,
    )


if __name__ == "__main__":
    main()
