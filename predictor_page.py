"""Individual Transaction Predictor & Batch CSV Scoring page."""

import hashlib
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import FEATURE_COLS, PCA_FEATURES
from src.predict import predict_transactions
from ui.data_service import (
    get_active_model_name,
    load_pipeline_cached,
    load_sample_test_cases_cached,
    record_predictions_to_db,
)
from ui.styles import render_page_header, risk_badge_html

KEY_HIGH_SIGNAL_PCA = ["V17", "V14", "V12", "V10", "V11", "V4"]
REMAINING_PCA = [c for c in PCA_FEATURES if c not in KEY_HIGH_SIGNAL_PCA]


def _init_form_state() -> None:
    """Ensure every transaction feature exists in st.session_state."""
    for col in FEATURE_COLS:
        key = f"tx_input_{col}"
        if key not in st.session_state:
            st.session_state[key] = 0.0


def _apply_preset_row(row: pd.Series, true_class: int | None = None, label: str = "") -> None:
    """Populate form input state from a real test-set row."""
    for col in FEATURE_COLS:
        st.session_state[f"tx_input_{col}"] = float(row[col])
    st.session_state["active_preset_info"] = {
        "label": label,
        "true_class": true_class,
    }


def _reset_form_inputs() -> None:
    """Reset all form feature inputs to 0.0."""
    for col in FEATURE_COLS:
        st.session_state[f"tx_input_{col}"] = 0.0
    st.session_state["active_preset_info"] = None


def _build_probability_gauge(prob: float) -> go.Figure:
    """Build an interactive fintech probability gauge chart (0-100%)."""
    pct = prob * 100.0
    bar_color = "#059669" if prob < 0.30 else ("#D97706" if prob < 0.70 else "#DC2626")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 34}},
            title={"text": "Fraud Probability Score", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 30], "color": "rgba(5, 150, 105, 0.14)"},
                    {"range": [30, 70], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [70, 100], "color": "rgba(220, 38, 38, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": 50.0,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(t=45, b=15, l=25, r=25))
    return fig


def render_predictor_page() -> None:
    """Render individual prediction form and batch CSV scoring with SQLite logging."""
    render_page_header(
        "Live Fraud Prediction Engine",
        "Score individual transactions or batch CSV files using the saved RobustScaler + XGBoost pipeline.",
    )

    pipeline, pipe_err = load_pipeline_cached()
    if pipe_err or pipeline is None:
        st.error(pipe_err or "Trained model pipeline could not be loaded.")
        st.info("Run `python -m src.train` to generate `artifacts/best_model_pipeline.joblib`.")
        return

    _init_form_state()
    samples_df, samples_err = load_sample_test_cases_cached()
    active_model = get_active_model_name()

    tab_single, tab_batch = st.tabs(["Single Transaction Form", "Batch CSV Scoring"])

    with tab_single:
        st.subheader("Quick-Load Held-Out Test Cases (Optional)")
        if samples_err or samples_df is None:
            st.warning(samples_err or "Sample test cases unavailable. Enter feature values manually below.")
        else:
            p_col1, p_col2, p_col3, p_col4 = st.columns([2.2, 1, 1, 0.8])
            options = [
                f"#{idx + 1} | {'FRAUD' if int(r['Class']) == 1 else 'GENUINE'} | Amount: ${r['Amount']:.2f} | Time: {r['Time']:.0f}s"
                for idx, (_, r) in enumerate(samples_df.iterrows())
            ]
            with p_col1:
                selected_idx = st.selectbox(
                    "Select a real untouched test-set transaction",
                    range(len(options)),
                    format_func=lambda i: options[i],
                )
            with p_col2:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                if st.button("Load Selected", width="stretch"):
                    row = samples_df.iloc[selected_idx]
                    _apply_preset_row(row, int(row["Class"]), options[selected_idx])
                    st.rerun()
            with p_col3:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                if st.button("Random Fraud Case", width="stretch"):
                    fraud_rows = samples_df[samples_df["Class"] == 1]
                    if not fraud_rows.empty:
                        row = fraud_rows.sample(n=1).iloc[0]
                        _apply_preset_row(row, 1, f"Held-out Fraud (${row['Amount']:.2f})")
                        st.rerun()
            with p_col4:
                st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                if st.button("Reset", width="stretch"):
                    _reset_form_inputs()
                    st.rerun()

            preset_info = st.session_state.get("active_preset_info")
            if preset_info:
                actual_txt = "Fraud (1)" if preset_info["true_class"] == 1 else "Genuine (0)"
                st.caption(f"Loaded held-out test transaction: **{preset_info['label']}** (Actual Label: **{actual_txt}**)")

        st.divider()
        st.subheader("Transaction Feature Inputs")

        with st.form("single_tx_prediction_form"):
            top_c1, top_c2 = st.columns(2)
            with top_c1:
                st.number_input(
                    "Time (seconds elapsed since first transaction)",
                    min_value=0.0,
                    step=10.0,
                    format="%.2f",
                    key="tx_input_Time",
                )
            with top_c2:
                st.number_input(
                    "Transaction Amount ($)",
                    min_value=0.0,
                    step=1.0,
                    format="%.2f",
                    key="tx_input_Amount",
                )

            st.markdown("**Key High-Signal PCA Features (Strongest Correlation with Fraud)**")
            key_cols = st.columns(3)
            for idx, feat in enumerate(KEY_HIGH_SIGNAL_PCA):
                with key_cols[idx % 3]:
                    st.number_input(feat, step=0.1, format="%.6f", key=f"tx_input_{feat}")

            with st.expander("Remaining Anonymized PCA Features (V1–V28)", expanded=False):
                rem_cols = st.columns(4)
                for idx, feat in enumerate(REMAINING_PCA):
                    with rem_cols[idx % 4]:
                        st.number_input(feat, step=0.1, format="%.6f", key=f"tx_input_{feat}")

            submitted = st.form_submit_button("Predict Fraud Risk", type="primary", width="stretch")

        if submitted:
            try:
                input_record = {col: float(st.session_state[f"tx_input_{col}"]) for col in FEATURE_COLS}
                if any(not math.isfinite(val) for val in input_record.values()):
                    st.error("All input values must be finite numbers.")
                elif input_record["Amount"] < 0 or input_record["Time"] < 0:
                    st.error("Time and Amount must be non-negative.")
                else:
                    input_df = pd.DataFrame([input_record], columns=FEATURE_COLS)
                    result_df = predict_transactions(pipeline, input_df)
                    tx_ids = record_predictions_to_db(result_df, source="Single Form")
                    res_dict = result_df.iloc[0].to_dict()
                    res_dict["Transaction_ID"] = tx_ids[0]
                    res_dict["Model_Name"] = active_model
                    st.session_state["last_single_result"] = res_dict
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        last_res = st.session_state.get("last_single_result")
        if last_res:
            prob = float(last_res["Fraud_Probability"])
            pred_class = int(last_res["Predicted_Class"])
            risk_level = str(last_res["Risk_Level"])
            is_fraud = pred_class == 1
            tx_id = last_res.get("Transaction_ID", "")
            model_used = last_res.get("Model_Name", active_model)

            st.divider()
            st.subheader("Prediction Result")
            res_left, res_right = st.columns([1.15, 1])

            with res_left:
                banner_cls = "fraud" if is_fraud else "genuine"
                title_txt = "FRAUDULENT TRANSACTION DETECTED" if is_fraud else "GENUINE TRANSACTION"
                desc_txt = (
                    "The model flagged this transaction above the 50% decision threshold. Immediate review recommended."
                    if is_fraud
                    else "This transaction falls below the fraud threshold and aligns with legitimate behavior."
                )
                st.markdown(
                    f"""
                    <div class="prediction-banner {banner_cls}">
                        <h3 style="margin: 0 0 0.35rem 0;">{title_txt}</h3>
                        <p style="margin: 0 0 0.65rem 0;">{desc_txt}</p>
                        <div>Risk Tier: {risk_badge_html(risk_level)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Amount", f"${float(last_res['Amount']):,.2f}")
                m2.metric("Fraud Probability", f"{prob * 100:.2f}%")
                m3.metric("Predicted Class", f"{last_res['Prediction_Label']} ({pred_class})")
                if tx_id:
                    st.caption(f"Stored in SQLite History | Transaction ID: `{tx_id}` | Model: **{model_used}**")

            with res_right:
                st.plotly_chart(_build_probability_gauge(prob), width="stretch")

    with tab_batch:
        st.subheader("Upload Transactions CSV for Batch Fraud Scoring")
        st.markdown(
            "Upload a `.csv` containing columns `Time`, `V1`–`V28`, and `Amount`. "
            "Every scored transaction is stored automatically in the SQLite Prediction History database."
        )

        if samples_df is not None:
            template_csv = samples_df[FEATURE_COLS].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Sample Input CSV (20 Real Held-Out Transactions)",
                data=template_csv,
                file_name="sample_transactions_input.csv",
                mime="text/csv",
            )

        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_bytes = uploaded_file.getvalue()
                file_sig = (
                    uploaded_file.name,
                    len(raw_bytes),
                    hashlib.sha256(raw_bytes).hexdigest(),
                )
                batch_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes))
                if batch_df.empty:
                    st.warning("The uploaded CSV file has 0 rows.")
                else:
                    scored_batch = predict_transactions(pipeline, batch_df)

                    # Persist each unique batch upload once to SQLite (avoids duplicates on rerun)
                    if st.session_state.get("last_batch_saved_sig") != file_sig:
                        tx_ids = record_predictions_to_db(scored_batch, source="Batch CSV")
                        st.session_state["last_batch_saved_sig"] = file_sig
                        st.session_state["last_batch_tx_ids"] = tx_ids
                    else:
                        tx_ids = st.session_state.get("last_batch_tx_ids", [])

                    if len(tx_ids) == len(scored_batch):
                        scored_batch["Transaction_ID"] = tx_ids

                    total_n = len(scored_batch)
                    fraud_n = int((scored_batch["Predicted_Class"] == 1).sum())
                    fraud_pct = (fraud_n / total_n) * 100.0
                    flagged_amt = float(scored_batch.loc[scored_batch["Predicted_Class"] == 1, "Amount"].sum())

                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("Rows Scored", f"{total_n:,}")
                    b2.metric("Flagged Fraud", f"{fraud_n:,}")
                    b3.metric("Flagged Rate", f"{fraud_pct:.2f}%")
                    b4.metric("Flagged Volume", f"${flagged_amt:,.2f}")

                    st.success(f"Stored {total_n:,} real transaction prediction(s) in SQLite history ({active_model}).")

                    display_cols = [
                        c for c in ["Transaction_ID", "Time", "Amount", "Prediction_Label", "Fraud_Probability", "Risk_Level"]
                        if c in scored_batch.columns
                    ]
                    st.dataframe(
                        scored_batch[display_cols].sort_values("Fraud_Probability", ascending=False),
                        width="stretch",
                        hide_index=True,
                    )

                    st.download_button(
                        "Download Scored Results CSV",
                        data=scored_batch.to_csv(index=False).encode("utf-8"),
                        file_name="scored_transactions.csv",
                        mime="text/csv",
                        width="stretch",
                    )
            except ValueError as exc:
                st.error(f"Validation error: {exc}")
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")
