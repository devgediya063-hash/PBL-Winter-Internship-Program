"""Overview & Transaction Analytics page using real statistics from creditcard.csv."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ui.data_service import compute_dataset_analytics, load_dataset_cached
from ui.styles import render_kpi_card, render_page_header


def render_analytics_page() -> None:
    """Render total transaction KPIs, fraud percentage visuals, and amount charts."""
    render_page_header(
        "Transaction Analytics & Fraud Overview",
        "Real-time statistics computed directly from dataset/creditcard.csv (284,807 transactions over 48 hours).",
    )

    df, err = load_dataset_cached()
    if err or df is None:
        st.error(err or "Failed to load transaction dataset.")
        st.info("Ensure `dataset/creditcard.csv` exists in the project directory.")
        return

    stats = compute_dataset_analytics(df)

    # Row 1: Primary Transaction KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Transactions",
            f"{stats['total_tx']:,}",
            f"Exact duplicates detected: {stats['dup_count']:,}",
            variant="",
        )
    with c2:
        render_kpi_card(
            "Genuine Transactions",
            f"{stats['genuine_count']:,}",
            f"{stats['genuine_pct']:.4f}% of all transactions",
            variant="success",
        )
    with c3:
        render_kpi_card(
            "Fraudulent Transactions",
            f"{stats['fraud_count']:,}",
            f"{stats['fraud_pct']:.4f}% ({stats['imbalance_ratio']:.1f}:1 ratio)",
            variant="danger",
        )
    with c4:
        render_kpi_card(
            "Total Transaction Volume",
            f"${stats['total_volume']:,.2f}",
            f"Fraud volume: ${stats['fraud_volume']:,.2f}",
            variant="teal",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Row 2: Amount Comparison KPIs
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        render_kpi_card(
            "Genuine Avg / Median",
            f"${stats['genuine_mean_amt']:,.2f}",
            f"Median: ${stats['genuine_median_amt']:,.2f}",
            variant="success",
        )
    with a2:
        render_kpi_card(
            "Fraud Avg / Median",
            f"${stats['fraud_mean_amt']:,.2f}",
            f"Median: ${stats['fraud_median_amt']:,.2f}",
            variant="danger",
        )
    with a3:
        render_kpi_card(
            "Max Genuine Amount",
            f"${stats['genuine_max_amt']:,.2f}",
            "Highest legitimate charge",
            variant="",
        )
    with a4:
        render_kpi_card(
            "Max Fraud Amount",
            f"${stats['fraud_max_amt']:,.2f}",
            "Highest fraudulent charge",
            variant="amber",
        )

    st.divider()

    # Section: Fraud Percentage Visualization
    st.subheader("1. Fraud Percentage & Hourly Risk Pattern")
    col_left, col_right = st.columns([1, 1.45])

    with col_left:
        donut_fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Genuine (0)", "Fraud (1)"],
                    values=[stats["genuine_count"], stats["fraud_count"]],
                    hole=0.62,
                    marker=dict(colors=["#0D9488", "#DC2626"], line=dict(color="#FFFFFF", width=2)),
                    textinfo="label+percent",
                    hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        donut_fig.update_layout(
            title="Genuine vs. Fraudulent Share (%)",
            height=380,
            margin=dict(t=55, b=20, l=20, r=20),
            annotations=[
                dict(
                    text=f"<b>{stats['fraud_pct']:.3f}%</b><br>Fraud Rate",
                    x=0.5,
                    y=0.5,
                    font_size=14,
                    showarrow=False,
                )
            ],
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
        st.plotly_chart(donut_fig, width="stretch")

    with col_right:
        hourly = stats["hourly_agg"]
        hourly_fig = make_subplots(specs=[[{"secondary_y": True}]])
        hourly_fig.add_trace(
            go.Bar(
                x=hourly["Hour"],
                y=hourly["Total"],
                name="Total Transactions",
                marker_color="rgba(37, 99, 235, 0.35)",
                hovertemplate="Hour %{x}:00<br>Total Tx: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        hourly_fig.add_trace(
            go.Scatter(
                x=hourly["Hour"],
                y=hourly["Fraud_Rate_Pct"],
                name="Fraud Rate (%)",
                mode="lines+markers",
                line=dict(color="#DC2626", width=2.8),
                marker=dict(size=7),
                hovertemplate="Hour %{x}:00<br>Fraud Rate: %{y:.3f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        hourly_fig.update_layout(
            title="Hourly Transaction Volume vs. Fraud Percentage",
            height=380,
            margin=dict(t=55, b=35, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(title="Hour of Day (0-23, relative to t=0)", dtick=2),
        )
        hourly_fig.update_yaxes(title_text="Total Transactions", secondary_y=False)
        hourly_fig.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True, showgrid=False)
        st.plotly_chart(hourly_fig, width="stretch")

    st.divider()

    # Section: Transaction Amount Charts
    st.subheader("2. Transaction Amount Analysis")
    amt_c1, amt_c2 = st.columns(2)

    with amt_c1:
        brackets = stats["bracket_agg"]
        bracket_fig = make_subplots(specs=[[{"secondary_y": True}]])
        bracket_fig.add_trace(
            go.Bar(
                x=brackets["Bracket"].astype(str),
                y=brackets["Frauds"],
                name="Fraud Count",
                marker_color="#DC2626",
                opacity=0.85,
                hovertemplate="<b>%{x}</b><br>Frauds: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        bracket_fig.add_trace(
            go.Scatter(
                x=brackets["Bracket"].astype(str),
                y=brackets["Fraud_Rate_Pct"],
                name="Fraud Rate (%)",
                mode="lines+markers+text",
                text=[f"{v:.2f}%" for v in brackets["Fraud_Rate_Pct"]],
                textposition="top center",
                line=dict(color="#1E3A8A", width=2.5),
                marker=dict(size=8),
                hovertemplate="<b>%{x}</b><br>Fraud Rate: %{y:.3f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        bracket_fig.update_layout(
            title="Fraud Count & Fraud Rate by Amount Bracket",
            height=400,
            margin=dict(t=55, b=35, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        bracket_fig.update_yaxes(title_text="Fraud Count", secondary_y=False)
        bracket_fig.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True, showgrid=False)
        st.plotly_chart(bracket_fig, width="stretch")

    with amt_c2:
        max_slider = st.slider(
            "Filter Amount Range ($ for zoomed comparison)",
            min_value=50,
            max_value=2500,
            value=500,
            step=50,
            key="analytics_amt_zoom",
        )
        g_vals = [v for v in stats["genuine_sample_amt"] if v <= max_slider]
        f_vals = [v for v in stats["fraud_all_amt"] if v <= max_slider]

        hist_fig = go.Figure()
        hist_fig.add_trace(
            go.Histogram(
                x=g_vals,
                histnorm="probability density",
                name="Genuine (0)",
                nbinsx=40,
                marker_color="#0D9488",
                opacity=0.55,
            )
        )
        hist_fig.add_trace(
            go.Histogram(
                x=f_vals,
                histnorm="probability density",
                name="Fraud (1)",
                nbinsx=40,
                marker_color="#DC2626",
                opacity=0.60,
            )
        )
        hist_fig.update_layout(
            barmode="overlay",
            title=f"Normalized Amount Density (Amount <= ${max_slider:,})",
            xaxis_title="Transaction Amount ($)",
            yaxis_title="Density",
            height=345,
            margin=dict(t=50, b=35, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(hist_fig, width="stretch")

    # Boxplot & Summary Table by Bracket
    with st.expander("View Log-Scale Amount Boxplot & Detailed Bracket Breakdown", expanded=False):
        box_col, tbl_col = st.columns([1.15, 1])
        with box_col:
            box_df = pd.DataFrame({
                "Amount_Plus_1": np.concatenate([
                    np.array(stats["genuine_sample_amt"]) + 1.0,
                    np.array(stats["fraud_all_amt"]) + 1.0,
                ]),
                "Class": (["Genuine (0)"] * len(stats["genuine_sample_amt"]))
                + (["Fraud (1)"] * len(stats["fraud_all_amt"])),
            })
            box_fig = px.box(
                box_df,
                x="Class",
                y="Amount_Plus_1",
                color="Class",
                color_discrete_map={"Genuine (0)": "#0D9488", "Fraud (1)": "#DC2626"},
                log_y=True,
                title="Amount Distribution Comparison (Log Scale, Amount + $1)",
            )
            box_fig.update_layout(showlegend=False, height=340, yaxis_title="Amount + $1 (Log Scale)")
            st.plotly_chart(box_fig, width="stretch")
        with tbl_col:
            display_brackets = stats["bracket_agg"].copy()
            display_brackets["Volume ($)"] = display_brackets["Volume"].map(lambda x: f"${x:,.2f}")
            display_brackets["Fraud Rate (%)"] = display_brackets["Fraud_Rate_Pct"].map(lambda x: f"{x:.4f}%")
            st.dataframe(
                display_brackets[["Bracket", "Total", "Genuine", "Frauds", "Fraud Rate (%)", "Volume ($)"]],
                width="stretch",
                hide_index=True,
            )
