"""Modern fintech CSS styling and reusable card/badge helpers."""

import html
import streamlit as st


def inject_fintech_css() -> None:
    """Inject clean, responsive fintech dashboard styling."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1360px;
            }
            .fintech-header {
                background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1E3A8A 100%);
                color: #F8FAFC;
                padding: 1.35rem 1.75rem;
                border-radius: 14px;
                margin-bottom: 1.25rem;
                border: 1px solid rgba(148, 163, 184, 0.25);
                box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
            }
            .fintech-header h1 {
                margin: 0;
                font-size: 1.65rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: #FFFFFF;
            }
            .fintech-header p {
                margin: 0.35rem 0 0 0;
                font-size: 0.95rem;
                color: #CBD5E1;
            }
            .kpi-card {
                background: var(--secondary-background-color, #F8FAFC);
                border: 1px solid rgba(148, 163, 184, 0.28);
                border-top: 4px solid #2563EB;
                border-radius: 12px;
                padding: 1rem 1.15rem;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
                height: 100%;
            }
            .kpi-card.danger { border-top-color: #DC2626; }
            .kpi-card.success { border-top-color: #059669; }
            .kpi-card.teal { border-top-color: #0D9488; }
            .kpi-card.amber { border-top-color: #D97706; }
            .kpi-label {
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                opacity: 0.78;
                margin-bottom: 0.35rem;
            }
            .kpi-value {
                font-size: 1.65rem;
                font-weight: 700;
                line-height: 1.2;
                margin-bottom: 0.25rem;
            }
            .kpi-sub {
                font-size: 0.82rem;
                opacity: 0.8;
            }
            .risk-badge {
                display: inline-block;
                padding: 0.3rem 0.75rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 700;
                letter-spacing: 0.03em;
            }
            .risk-low { background-color: rgba(5, 150, 105, 0.16); color: #059669; border: 1px solid rgba(5, 150, 105, 0.35); }
            .risk-medium { background-color: rgba(217, 119, 6, 0.16); color: #D97706; border: 1px solid rgba(217, 119, 6, 0.35); }
            .risk-high { background-color: rgba(220, 38, 38, 0.16); color: #DC2626; border: 1px solid rgba(220, 38, 38, 0.35); }
            .prediction-banner {
                padding: 1.15rem 1.35rem;
                border-radius: 12px;
                margin-bottom: 1rem;
                border-left: 6px solid;
            }
            .prediction-banner.genuine {
                background-color: rgba(5, 150, 105, 0.10);
                border-left-color: #059669;
            }
            .prediction-banner.fraud {
                background-color: rgba(220, 38, 38, 0.10);
                border-left-color: #DC2626;
            }
            .section-caption {
                font-size: 0.88rem;
                opacity: 0.82;
                margin-bottom: 0.75rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent fintech banner header at the top of each page."""
    st.markdown(
        f"""
        <div class="fintech-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", variant: str = "") -> None:
    """Render a styled KPI metric card."""
    variant_cls = f" {variant}" if variant else ""
    st.markdown(
        f"""
        <div class="kpi-card{variant_cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_level: str) -> str:
    """Return an HTML badge for Low/Medium/High risk levels."""
    cls = "risk-low"
    if risk_level == "High Risk":
        cls = "risk-high"
    elif risk_level == "Medium Risk":
        cls = "risk-medium"
    return f'<span class="risk-badge {cls}">{html.escape(risk_level)}</span>'
