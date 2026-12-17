"""Cached data, model, metrics, and SQLite transaction history services with safe error handling."""

import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from config import (
    BEST_MODEL_PATH,
    DATA_PATH,
    DISPLAY_HISTORY_LIMIT,
    FEATURE_COLS,
    HISTORY_CSV_PATH,
    HISTORY_DB_PATH,
    METRICS_JSON_PATH,
    SAMPLE_TEST_PATH,
)
from src.data_loader import load_raw_dataset
from src.history_db import (
    clear_all_history,
    fetch_all_history,
    fetch_latest_history,
    get_history_summary,
    init_history_db,
    insert_predictions,
)
from src.predict import load_trained_pipeline


@st.cache_data(show_spinner="Loading credit card transaction dataset...")
def load_dataset_cached() -> tuple[pd.DataFrame | None, str | None]:
    """Load the raw Kaggle dataset safely with descriptive errors."""
    try:
        df = load_raw_dataset(DATA_PATH)
        return df, None
    except Exception as exc:
        return None, f"Unable to load dataset ({DATA_PATH}): {exc}"


@st.cache_data(show_spinner="Computing transaction analytics...")
def compute_dataset_analytics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real summary statistics and aggregated distributions from creditcard.csv."""
    total_tx = int(len(df))
    dup_count = int(df.duplicated().sum())
    genuine_mask = df["Class"] == 0
    fraud_mask = df["Class"] == 1

    genuine_count = int(genuine_mask.sum())
    fraud_count = int(fraud_mask.sum())
    genuine_pct = (genuine_count / total_tx) * 100.0 if total_tx else 0.0
    fraud_pct = (fraud_count / total_tx) * 100.0 if total_tx else 0.0

    total_volume = float(df["Amount"].sum())
    genuine_volume = float(df.loc[genuine_mask, "Amount"].sum())
    fraud_volume = float(df.loc[fraud_mask, "Amount"].sum())

    genuine_amt = df.loc[genuine_mask, "Amount"]
    fraud_amt = df.loc[fraud_mask, "Amount"]

    hourly_df = pd.DataFrame({
        "Hour": (np.floor(df["Time"] / 3600.0) % 24).astype(int),
        "Class": df["Class"].astype(int),
    })
    hourly_agg = (
        hourly_df.groupby("Hour")["Class"]
        .agg(Total="count", Frauds="sum")
        .reset_index()
    )
    hourly_agg["Genuine"] = hourly_agg["Total"] - hourly_agg["Frauds"]
    hourly_agg["Fraud_Rate_Pct"] = (hourly_agg["Frauds"] / hourly_agg["Total"]) * 100.0

    bins = [-0.01, 10.0, 50.0, 200.0, 1000.0, float("inf")]
    labels = ["$0 - $10", "$10 - $50", "$50 - $200", "$200 - $1,000", "> $1,000"]
    bracket_df = pd.DataFrame({
        "Bracket": pd.cut(df["Amount"], bins=bins, labels=labels),
        "Class": df["Class"].astype(int),
        "Amount": df["Amount"],
    })
    bracket_agg = (
        bracket_df.groupby("Bracket", observed=False)
        .agg(Total=("Class", "count"), Frauds=("Class", "sum"), Volume=("Amount", "sum"))
        .reset_index()
    )
    bracket_agg["Genuine"] = bracket_agg["Total"] - bracket_agg["Frauds"]
    bracket_agg["Fraud_Rate_Pct"] = np.where(
        bracket_agg["Total"] > 0,
        (bracket_agg["Frauds"] / bracket_agg["Total"]) * 100.0,
        0.0,
    )

    genuine_sample_amt = genuine_amt.sample(n=min(15000, len(genuine_amt)), random_state=42).tolist()
    fraud_all_amt = fraud_amt.tolist()

    return {
        "total_tx": total_tx,
        "dup_count": dup_count,
        "genuine_count": genuine_count,
        "fraud_count": fraud_count,
        "genuine_pct": genuine_pct,
        "fraud_pct": fraud_pct,
        "imbalance_ratio": (genuine_count / fraud_count) if fraud_count else 0.0,
        "total_volume": total_volume,
        "genuine_volume": genuine_volume,
        "fraud_volume": fraud_volume,
        "genuine_mean_amt": float(genuine_amt.mean()),
        "genuine_median_amt": float(genuine_amt.median()),
        "genuine_max_amt": float(genuine_amt.max()),
        "fraud_mean_amt": float(fraud_amt.mean()),
        "fraud_median_amt": float(fraud_amt.median()),
        "fraud_max_amt": float(fraud_amt.max()),
        "hourly_agg": hourly_agg,
        "bracket_agg": bracket_agg,
        "genuine_sample_amt": genuine_sample_amt,
        "fraud_all_amt": fraud_all_amt,
    }


@st.cache_resource(show_spinner="Loading trained fraud detection pipeline...")
def load_pipeline_cached() -> tuple[Any | None, str | None]:
    """Load the saved preprocessing + ML model pipeline safely."""
    try:
        pipeline = load_trained_pipeline(BEST_MODEL_PATH)
        return pipeline, None
    except Exception as exc:
        return None, f"Unable to load trained model pipeline ({BEST_MODEL_PATH}): {exc}"


@st.cache_data
def load_model_metrics_cached() -> tuple[dict[str, Any] | None, str | None]:
    """Load measured model comparison metrics from JSON."""
    try:
        if not METRICS_JSON_PATH.exists():
            return None, f"Model comparison metrics file not found at: {METRICS_JSON_PATH}"
        with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data, None
    except Exception as exc:
        return None, f"Failed to read model comparison metrics: {exc}"


@st.cache_data
def load_sample_test_cases_cached() -> tuple[pd.DataFrame | None, str | None]:
    """Load real held-out test-set examples for convenient single-transaction testing."""
    try:
        if not SAMPLE_TEST_PATH.exists():
            return None, f"Sample test cases file not found at: {SAMPLE_TEST_PATH}"
        df = pd.read_csv(SAMPLE_TEST_PATH)
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            return None, f"Sample test file missing columns: {missing}"
        return df, None
    except Exception as exc:
        return None, f"Failed to read sample test cases: {exc}"


def get_active_model_name() -> str:
    """Return the active trained model name from evaluation metadata or pipeline."""
    metrics_data, _ = load_model_metrics_cached()
    if metrics_data and metrics_data.get("best_model_name"):
        return str(metrics_data["best_model_name"])
    pipeline, _ = load_pipeline_cached()
    if pipeline is not None and hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps:
        return type(pipeline.named_steps["classifier"]).__name__
    return "XGBoost"


def ensure_history_db() -> None:
    """Ensure SQLite database is initialized."""
    init_history_db(HISTORY_DB_PATH)


def record_predictions_to_db(scored_df: pd.DataFrame, source: str) -> list[str]:
    """Persist scored real predictions into SQLite and return generated Transaction IDs."""
    model_name = get_active_model_name()
    return insert_predictions(
        scored_df=scored_df,
        source=source,
        model_name=model_name,
        db_path=HISTORY_DB_PATH,
    )


def get_prediction_history_summary() -> dict[str, int]:
    """Return Total, Genuine, and Fraud counts across all SQLite records."""
    return get_history_summary(HISTORY_DB_PATH)


def load_prediction_history(
    search_tx_id: str = "",
    prediction_filter: list[str] | None = None,
    sort_order: str = "Latest First",
    limit: int = DISPLAY_HISTORY_LIMIT,
) -> pd.DataFrame:
    """Load up to the latest 25 matching records from SQLite."""
    return fetch_latest_history(
        limit=limit,
        search_tx_id=search_tx_id,
        prediction_filter=prediction_filter,
        sort_order=sort_order,
        db_path=HISTORY_DB_PATH,
    )


def load_all_prediction_history() -> pd.DataFrame:
    """Load all persisted SQLite records for full CSV audit export."""
    return fetch_all_history(HISTORY_DB_PATH)


def clear_prediction_history() -> None:
    """Clear all stored prediction history from SQLite and remove legacy CSV if present."""
    clear_all_history(HISTORY_DB_PATH)
    if HISTORY_CSV_PATH.exists():
        HISTORY_CSV_PATH.unlink()
