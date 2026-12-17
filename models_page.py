"""Model Performance & Evaluation Comparison page using measured test-set results."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ui.data_service import load_model_metrics_cached
from ui.styles import render_kpi_card, render_page_header


def render_models_page() -> None:
    """Render measured evaluation metrics, PR curves, and confusion matrices."""
    render_page_header(
        "ML Model Benchmarks & Evaluation",
        "Measured on the untouched stratified 20% test set (SMOTE & RobustScaler applied strictly to training data).",
    )

    data, err = load_model_metrics_cached()
    if err or data is None:
        st.error(err or "Model evaluation results could not be loaded.")
        st.info("Run `python -m src.train` to train models and generate `artifacts/model_comparison.json`.")
        return

    ds_stats = data.get("dataset_stats", {})
    models = data.get("models", [])
    best_name = data.get("best_model_name", "XGBoost")

    if not models:
        st.warning("No model evaluation records were found in `model_comparison.json`.")
        return

    best_record = next((m for m in models if m["model_name"] == best_name), models[0])

    # Top Summary KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Selected Best Model",
            best_name,
            "Highest PR-AUC on test set",
            variant="teal",
        )
    with c2:
        render_kpi_card(
            "Best PR-AUC",
            f"{best_record['pr_auc']:.4f}",
            f"F1-Score: {best_record['f1_score']:.4f}",
            variant="success",
        )
    with c3:
        render_kpi_card(
            "Test Set Size",
            f"{ds_stats.get('test_rows', 0):,}",
            f"Genuine: {ds_stats.get('test_genuine', 0):,} | Fraud: {ds_stats.get('test_fraud', 0):,}",
            variant="",
        )
    with c4:
        render_kpi_card(
            "SMOTE Train Balance",
            f"{ds_stats.get('smote_train_total_rows', 0):,}",
            f"{ds_stats.get('smote_train_rows_per_class', 0):,} per class (Train only)",
            variant="amber",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Measured Comparison Table
    st.subheader("1. Side-by-Side Model Metrics")
    table_df = pd.DataFrame([
        {
            "Model": m["model_name"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "PR-AUC": m["pr_auc"],
            "TN": m["tn"],
            "FP (False Alarms)": m["fp"],
            "FN (Missed Fraud)": m["fn"],
            "TP (Caught Fraud)": m["tp"],
            "Train Time (s)": m["train_seconds"],
        }
        for m in models
    ])
    st.dataframe(
        table_df.style.highlight_max(subset=["Precision", "Recall", "F1-Score", "PR-AUC"], color="rgba(13, 148, 136, 0.22)")
        .format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}", "PR-AUC": "{:.4f}", "Train Time (s)": "{:.2f}"}),
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Interactive PR Curves & Metric Bar Chart
    st.subheader("2. Precision-Recall Curves & Metric Trade-offs")
    col_pr, col_bar = st.columns(2)

    palette = ["#64748B", "#D97706", "#0D9488", "#DC2626"]
    with col_pr:
        pr_fig = go.Figure()
        for m, color in zip(models, palette):
            curve = m.get("pr_curve", {})
            pr_fig.add_trace(
                go.Scatter(
                    x=curve.get("recall", []),
                    y=curve.get("precision", []),
                    mode="lines",
                    name=f"{m['model_name']} (PR-AUC={m['pr_auc']:.4f})",
                    line=dict(width=2.6, color=color),
                    hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
                )
            )
        pr_fig.update_layout(
            title="Precision-Recall Curves (Untouched Test Set)",
            xaxis_title="Recall (Fraud Caught)",
            yaxis_title="Precision (Alarm Accuracy)",
            xaxis=dict(range=[0, 1.02]),
            yaxis=dict(range=[0, 1.05]),
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
            margin=dict(t=50, b=80, l=25, r=20),
        )
        st.plotly_chart(pr_fig, width="stretch")

    with col_bar:
        bar_fig = go.Figure()
        metric_specs = [
            ("precision", "Precision", "#1E3A8A"),
            ("recall", "Recall", "#0D9488"),
            ("f1_score", "F1-Score", "#D97706"),
            ("pr_auc", "PR-AUC", "#DC2626"),
        ]
        model_names = [m["model_name"] for m in models]
        for key, label, color in metric_specs:
            bar_fig.add_trace(
                go.Bar(
                    name=label,
                    x=model_names,
                    y=[m[key] for m in models],
                    marker_color=color,
                    text=[f"{m[key]:.2f}" for m in models],
                    textposition="outside",
                )
            )
        bar_fig.update_layout(
            barmode="group",
            title="Model Metric Comparison",
            yaxis=dict(title="Score", range=[0, 1.12]),
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
            margin=dict(t=50, b=80, l=25, r=20),
        )
        st.plotly_chart(bar_fig, width="stretch")

    st.divider()

    # Interactive 2x2 Confusion Matrices
    st.subheader("3. Confusion Matrices on Untouched Test Set")
    cm_fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            f"{m['model_name']} (Precision={m['precision']:.3f}, Recall={m['recall']:.3f})"
            for m in models
        ],
        horizontal_spacing=0.14,
        vertical_spacing=0.18,
    )
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for (r_idx, c_idx), m in zip(positions, models):
        z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        text_labels = [
            [f"TN: {m['tn']:,}", f"FP: {m['fp']:,}"],
            [f"FN: {m['fn']:,}", f"TP: {m['tp']:,}"],
        ]
        cm_fig.add_trace(
            go.Heatmap(
                z=z,
                x=["Pred Genuine (0)", "Pred Fraud (1)"],
                y=["Actual Genuine (0)", "Actual Fraud (1)"],
                text=text_labels,
                texttemplate="%{text}",
                textfont={"size": 13},
                colorscale="Blues",
                showscale=False,
                hovertemplate="%{y} | %{x}<br>Count: %{z:,}<extra></extra>",
            ),
            row=r_idx,
            col=c_idx,
        )
        cm_fig.update_yaxes(autorange="reversed", row=r_idx, col=c_idx)

    cm_fig.update_layout(height=580, margin=dict(t=50, b=30, l=40, r=30))
    st.plotly_chart(cm_fig, width="stretch")
