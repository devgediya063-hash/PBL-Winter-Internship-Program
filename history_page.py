"""Professional Transaction Prediction History page backed by persistent SQLite storage."""

import streamlit as st

from config import DISPLAY_HISTORY_LIMIT
from ui.data_service import (
    clear_prediction_history,
    get_prediction_history_summary,
    load_all_prediction_history,
    load_prediction_history,
)
from ui.styles import render_kpi_card, render_page_header


@st.dialog("Confirm Clear Prediction History")
def _confirm_clear_history_dialog(total_records: int) -> None:
    """Ask for explicit confirmation before deleting stored records from SQLite."""
    st.warning(
        f"Are you sure you want to permanently delete all **{total_records:,}** transaction "
        "prediction record(s) from the SQLite database? This action cannot be undone."
    )
    col_cancel, col_confirm = st.columns(2)
    with col_cancel:
        if st.button("Cancel", width="stretch"):
            st.rerun()
    with col_confirm:
        if st.button("Yes, Clear All History", type="primary", width="stretch"):
            clear_prediction_history()
            st.session_state["history_cleared_banner"] = True
            st.rerun()


def render_history_page() -> None:
    """Render persistent SQLite history showing the latest 25 predictions with search, filters, and export."""
    render_page_header(
        "Transaction Prediction History",
        "Persistent SQLite audit log of real model predictions (displays the latest 25 records while preserving all history).",
    )

    if st.session_state.pop("history_cleared_banner", False):
        st.success("All transaction prediction history has been cleared from SQLite.")

    summary = get_prediction_history_summary()
    total_db = summary["total_count"]
    genuine_db = summary["genuine_count"]
    fraud_db = summary["fraud_count"]

    if total_db == 0:
        st.info(
            "No real transaction predictions have been recorded in SQLite yet. "
            "Go to **Fraud Prediction** in the sidebar to score an individual transaction or upload a batch CSV."
        )
        return

    # Summary Cards: Total, Genuine, Fraud (across full persistent SQLite database)
    genuine_pct = (genuine_db / total_db) * 100.0
    fraud_pct = (fraud_db / total_db) * 100.0

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card(
            "Total Transactions",
            f"{total_db:,}",
            "Persisted in SQLite database",
            variant="",
        )
    with k2:
        render_kpi_card(
            "Genuine Transactions",
            f"{genuine_db:,}",
            f"{genuine_pct:.2f}% of all scored predictions",
            variant="success",
        )
    with k3:
        render_kpi_card(
            "Fraudulent Transactions",
            f"{fraud_db:,}",
            f"{fraud_pct:.2f}% of all scored predictions",
            variant="danger",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Controls: Search by Transaction ID, Genuine/Fraud filter, Latest/Oldest sort, Export & Clear
    c_search, c_filter, c_sort = st.columns([1.4, 1.3, 1.0])
    with c_search:
        search_tx_id = st.text_input(
            "Search by Transaction ID",
            placeholder="e.g. TX-20261217...",
            key="history_search_tx_id",
        )
    with c_filter:
        pred_filter = st.multiselect(
            "Filter by Prediction",
            options=["Genuine", "Fraud"],
            default=["Genuine", "Fraud"],
            key="history_pred_filter",
        )
    with c_sort:
        sort_order = st.selectbox(
            "Sort Order",
            options=["Latest First", "Oldest First"],
            index=0,
            key="history_sort_order",
        )

    displayed_df = load_prediction_history(
        search_tx_id=search_tx_id,
        prediction_filter=pred_filter,
        sort_order=sort_order,
        limit=DISPLAY_HISTORY_LIMIT,
    )

    info_col, exp_col, full_col, clr_col = st.columns([2.2, 1.0, 1.15, 1.0])
    with info_col:
        shown_n = len(displayed_df)
        if total_db > DISPLAY_HISTORY_LIMIT and not search_tx_id.strip():
            st.caption(
                f"Showing latest **{shown_n}** of **{total_db:,}** stored records "
                f"({total_db - shown_n:,} older record(s) remain safely preserved in SQLite)."
            )
        else:
            st.caption(
                f"Displaying **{shown_n}** record(s) (capped at latest {DISPLAY_HISTORY_LIMIT}; "
                f"**{total_db:,}** total stored in SQLite)."
            )

    with exp_col:
        st.download_button(
            "Export CSV",
            data=displayed_df.to_csv(index=False).encode("utf-8"),
            file_name="transaction_prediction_history_latest25.csv",
            mime="text/csv",
            width="stretch",
            disabled=displayed_df.empty,
        )
    with full_col:
        all_db_df = load_all_prediction_history()
        st.download_button(
            "Export All SQLite",
            data=all_db_df.to_csv(index=False).encode("utf-8"),
            file_name="transaction_prediction_history_all.csv",
            mime="text/csv",
            width="stretch",
            disabled=all_db_df.empty,
        )
    with clr_col:
        if st.button("Clear History", width="stretch"):
            _confirm_clear_history_dialog(total_db)

    if displayed_df.empty:
        st.info("No prediction records match your current Transaction ID search or filter criteria.")
        return

    table_df = displayed_df[
        [
            "transaction_id",
            "created_at",
            "amount",
            "prediction_label",
            "fraud_probability_pct",
            "risk_level",
            "model_name",
            "source",
        ]
    ].rename(
        columns={
            "transaction_id": "Transaction ID",
            "created_at": "Date & Time",
            "amount": "Amount ($)",
            "prediction_label": "Prediction",
            "fraud_probability_pct": "Fraud Probability (%)",
            "risk_level": "Risk Level",
            "model_name": "Model",
            "source": "Source",
        }
    )

    st.dataframe(
        table_df.style.format(
            {
                "Amount ($)": "${:,.2f}",
                "Fraud Probability (%)": "{:.4f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )
