"""Main Streamlit entry point for the Credit Card Fraud Detection Fintech Dashboard."""

import streamlit as st

st.set_page_config(
    page_title="FraudGuard AI | Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.analytics_page import render_analytics_page
from ui.data_service import (
    ensure_history_db,
    get_prediction_history_summary,
    load_dataset_cached,
    load_model_metrics_cached,
    load_pipeline_cached,
)
from ui.history_page import render_history_page
from ui.models_page import render_models_page
from ui.predictor_page import render_predictor_page
from ui.styles import inject_fintech_css

inject_fintech_css()
ensure_history_db()

# Sidebar Navigation & System Health Panel
with st.sidebar:
    st.markdown("## 🛡️ FraudGuard AI")
    st.caption("Credit Card Fraud Intelligence")
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "Overview & Analytics",
            "Fraud Prediction",
            "Model Performance",
            "Transaction History",
        ],
        index=0,
    )

    st.divider()
    st.markdown("**System Status**")
    pipeline, pipe_err = load_pipeline_cached()
    metrics_data, metrics_err = load_model_metrics_cached()
    df_raw, data_err = load_dataset_cached()

    if pipeline is not None:
        best_name = metrics_data.get("best_model_name", "XGBoost") if metrics_data else "Saved Pipeline"
        st.success(f"Model Ready: {best_name}")
    else:
        st.error("Model Unavailable")

    if df_raw is not None:
        st.info(f"Dataset: {len(df_raw):,} transactions")
    else:
        st.warning("Dataset Unavailable")

    history_summary = get_prediction_history_summary()
    st.caption(f"SQLite History: {history_summary['total_count']:,} record(s)")

    if metrics_err:
        st.caption(f"Metrics note: {metrics_err}")
    if data_err:
        st.caption(f"Data note: {data_err}")
    if pipe_err:
        st.caption(f"Model note: {pipe_err}")

# Route to Selected View
if page == "Overview & Analytics":
    render_analytics_page()
elif page == "Fraud Prediction":
    render_predictor_page()
elif page == "Model Performance":
    render_models_page()
elif page == "Transaction History":
    render_history_page()
