"""Final holdout prediction script using the champion model for MP118."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from mp118.model_validation import (
    load_champion_model,
    predict_records,
    validate_champion_model,
)
from mp118.train import load_params


def generate_holdout_predictions(
    params_path: str | Path = "params.yaml",
    holdout_path: str | Path | None = None,
    model_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate and validate holdout_predictions.csv using the champion model."""
    params = load_params(params_path)
    resolved_holdout = Path(holdout_path or params["data"]["holdout_path"])
    resolved_model = Path(model_path or params["outputs"]["champion_model_path"])
    resolved_output = Path(
        output_path or params["outputs"]["holdout_predictions_path"]
    )
    id_col = str(params["data"].get("id_column", "record_id"))

    if not resolved_holdout.exists():
        raise FileNotFoundError(f"Holdout features file not found: {resolved_holdout}")

    validate_champion_model(resolved_model)
    model = load_champion_model(resolved_model)

    holdout_df = pd.read_csv(resolved_holdout)
    if holdout_df.empty:
        raise ValueError("Holdout features dataset is empty.")
    if id_col not in holdout_df.columns:
        raise ValueError(f"ID column '{id_col}' not found in {resolved_holdout}.")
    if holdout_df[id_col].isna().any():
        raise ValueError(f"ID column '{id_col}' contains missing values.")
    if holdout_df[id_col].duplicated().any():
        raise ValueError(f"ID column '{id_col}' contains duplicate values.")

    predictions = predict_records(model, holdout_df)

    out_df = pd.DataFrame(
        {
            "record_id": holdout_df[id_col].values,
            "prediction": predictions,
        }
    )

    if list(out_df.columns) != ["record_id", "prediction"]:
        raise RuntimeError("Output columns must be exactly ['record_id', 'prediction'].")
    if len(out_df) != len(holdout_df):
        raise RuntimeError("Output row count does not match holdout input row count.")

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(resolved_output, index=False)

    return {
        "input_rows": int(len(holdout_df)),
        "output_rows": int(len(out_df)),
        "columns": list(out_df.columns),
        "model_path": str(resolved_model),
        "output_path": str(resolved_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate final holdout predictions with the champion model."
    )
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    parser.add_argument("--holdout-path", default=None, help="Override holdout CSV path")
    parser.add_argument("--model-path", default=None, help="Override champion model path")
    parser.add_argument("--output-path", default=None, help="Override output CSV path")
    args = parser.parse_args()

    summary = generate_holdout_predictions(
        params_path=args.params,
        holdout_path=args.holdout_path,
        model_path=args.model_path,
        output_path=args.output_path,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
