"""Inference helpers for scoring single or batch transactions with the saved pipeline."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import BEST_MODEL_PATH, FEATURE_COLS


def load_trained_pipeline(model_path: Path = BEST_MODEL_PATH) -> Any:
    """Load the saved preprocessing + model pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model pipeline not found at: {model_path}")
    return joblib.load(model_path)


def classify_risk(probability: float) -> str:
    """Map fraud probability to a human-readable risk tier."""
    if probability >= 0.70:
        return "High Risk"
    if probability >= 0.30:
        return "Medium Risk"
    return "Low Risk"


def validate_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and coerce transaction feature columns before model inference.

    Ensures non-empty input, required schema, finite numeric values, and non-negative
    Time and Amount.
    """
    if df.empty:
        raise ValueError("Input contains 0 rows.")

    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    numeric_df = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    if numeric_df.isna().any().any():
        raise ValueError("Input contains missing or non-numeric values in required feature columns.")

    if not np.isfinite(numeric_df.to_numpy(dtype=float)).all():
        raise ValueError("Input contains infinite (inf / -inf) values in required feature columns.")

    if (numeric_df["Time"] < 0).any() or (numeric_df["Amount"] < 0).any():
        raise ValueError("Time and Amount must be non-negative (>= 0).")

    validated = df.copy()
    for col in FEATURE_COLS:
        validated[col] = numeric_df[col].astype(float)
    return validated


def predict_transactions(pipeline: Any, df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate input features and return predictions, fraud probabilities, and risk labels.
    """
    validated_df = validate_feature_dataframe(df)
    X = validated_df[FEATURE_COLS]
    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)[:, 1]

    output = validated_df.copy()
    output["Fraud_Probability"] = probs.round(6)
    output["Predicted_Class"] = preds.astype(int)
    output["Prediction_Label"] = output["Predicted_Class"].map({0: "Genuine", 1: "Fraud"})
    output["Risk_Level"] = [classify_risk(float(p)) for p in probs]
    return output
