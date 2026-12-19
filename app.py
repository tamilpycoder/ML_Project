from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import model

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.svg"
STYLE_PATH = ASSETS_DIR / "style.css"

st.set_page_config(
    page_title="PayShield AI — Payment Security",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else ":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG_CARD = "#1B2638"
BG_INPUT = "#243449"
BORDER = "#344256"
TEXT_PRIMARY = "#E5EAF1"
TEXT_SECONDARY = "#94A3B8"
COLOR_PRIMARY = "#36B7A5"
COLOR_SECONDARY = "#D6B477"
COLOR_SUCCESS = "#36B7A5"
COLOR_DANGER = "#E06B70"
GRID_COLOR = "rgba(52, 66, 86, 0.55)"


@st.cache_data
def _load_logo_data_uri() -> str:
    if not LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _inject_styles() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.html(f"<style>{css}</style>")


def _chart_layout(
    fig: go.Figure,
    height: int = 275,
    show_legend: bool = True,
    x_title: str | None = None,
    y_title: str | None = None,
) -> go.Figure:
    top_pad = 38 if show_legend else 18
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_SECONDARY, size=12),
        margin=dict(l=14, r=14, t=top_pad, b=16),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=TEXT_PRIMARY, size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color=TEXT_SECONDARY, size=11)) if x_title else None,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=TEXT_SECONDARY, size=11),
            linecolor=BORDER,
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color=TEXT_SECONDARY, size=11)) if y_title else None,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=TEXT_SECONDARY, size=11),
            linecolor=BORDER,
        ),
        hoverlabel=dict(
            bgcolor=BG_INPUT,
            bordercolor=BORDER,
            font=dict(color=TEXT_PRIMARY, size=12),
        ),
    )
    return fig


def _page_header(title: str, subtitle: str) -> None:
    st.html(
        f"""
        <div class="ps-page-header">
            <h1 class="ps-page-title">{title}</h1>
            <p class="ps-page-subtitle">{subtitle}</p>
        </div>
        """
    )


def _group_header(letter: str, title: str) -> None:
    st.html(
        f"""
        <div class="ps-group-header">
            <span class="ps-group-index">{letter}</span>
            <span>{title}</span>
        </div>
        """
    )


def _plain_risk_factor(raw_reason: str) -> str:
    text = raw_reason.strip()
    if text.startswith("International transaction"):
        return "Cross-border international transaction"
    if "failed transactions in the last 24 hours" in text or "failed transaction in the last 24 hours" in text:
        return text.split(" (")[0]
    if "High short-term velocity" in text:
        return text.split(" (threshold")[0]
    if "Elevated merchant risk score" in text:
        return "Elevated merchant risk score"
    if "Elevated IP risk score" in text:
        return "Elevated IP risk score"
    if "Large geographical jump" in text:
        return "Unusual distance from the previous transaction"
    if "Low transaction amount" in text:
        return "Unusually low transaction amount"
    if "High transaction amount" in text:
        return "Unusually high transaction amount"
    if "Large deviation from user average spend" in text:
        return "Large difference from the customer's typical spend"
    if "Late-night / early-morning transaction hour" in text:
        return "Late-night or early-morning transaction time"
    return text


@st.cache_resource
def get_security_engine():
    return model.load_artifacts()


@st.cache_data
def get_transactions() -> pd.DataFrame:
    df = model.load_data()
    df["timestamp"] = pd.to_datetime(df["transaction_time"])
    df["date"] = df["timestamp"].dt.date
    df["status_label"] = df["is_fraud"].map({0: "Genuine", 1: "Fraudulent"})
    return df


def render_sidebar() -> str:
    logo_uri = _load_logo_data_uri()
    logo_img = (
        f'<img class="ps-brand-logo" src="{logo_uri}" alt="PayShield AI" width="40" height="40" />'
        if logo_uri
        else ""
    )
    with st.sidebar:
        st.html(
            f"""
            <div class="ps-brand">
                {logo_img}
                <div class="ps-brand-text">
                    <div class="ps-brand-name">PayShield AI</div>
                    <div class="ps-brand-sub">PAYMENT SECURITY</div>
                </div>
            </div>
            <div class="ps-nav-label">Menu</div>
            """
        )
        choice = st.radio(
            "Navigation",
            options=[
                ":material/home:  Overview",
                ":material/verified_user:  Fraud Detection",
                ":material/bar_chart:  Analytics",
            ],
            label_visibility="collapsed",
        )
    if "Fraud Detection" in choice:
        return "Fraud Detection"
    if "Analytics" in choice:
        return "Analytics"
    return "Overview"


def render_overview(df: pd.DataFrame) -> None:
    _page_header(
        "Welcome to PayShield AI",
        "Your payment security overview.",
    )

    total_txns = int(len(df))
    fraud_txns = int((df["is_fraud"] == 1).sum())
    genuine_txns = total_txns - fraud_txns
    fraud_rate = (fraud_txns / total_txns) * 100 if total_txns else 0.0

    st.html(
        f"""
        <div class="ps-kpi-grid">
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Total Transactions</div>
                <div class="ps-kpi-value">{total_txns:,}</div>
                <div class="ps-kpi-meta">All recorded payments</div>
            </div>
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Genuine Transactions</div>
                <div class="ps-kpi-value ps-accent-success">{genuine_txns:,}</div>
                <div class="ps-kpi-meta">{(genuine_txns / total_txns) * 100:.2f}% of total</div>
            </div>
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Fraudulent Transactions</div>
                <div class="ps-kpi-value ps-accent-danger">{fraud_txns:,}</div>
                <div class="ps-kpi-meta">Flagged for attention</div>
            </div>
            <div class="ps-kpi-card">
                <div class="ps-kpi-label">Fraud Rate</div>
                <div class="ps-kpi-value ps-accent-gold">{fraud_rate:.2f}%</div>
                <div class="ps-kpi-meta">Share flagged as fraud</div>
            </div>
        </div>
        """
    )

    col_dist, col_trend = st.columns([2, 3], gap="medium")

    with col_dist:
        with st.container(border=True, height="stretch"):
            st.html('<p class="ps-section-title">Transaction Distribution</p>')
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Genuine", "Fraudulent"],
                        values=[genuine_txns, fraud_txns],
                        hole=0.68,
                        marker=dict(
                            colors=[COLOR_SUCCESS, COLOR_DANGER],
                            line=dict(color=BG_CARD, width=2),
                        ),
                        textinfo="percent",
                        textfont=dict(color=TEXT_PRIMARY, size=12),
                        hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
                    )
                ]
            )
            fig_donut.update_layout(
                annotations=[
                    dict(
                        text=f"<b>{fraud_rate:.2f}%</b><br><span style='font-size:11px;color:{TEXT_SECONDARY}'>Fraud rate</span>",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color=TEXT_PRIMARY, size=16),
                    )
                ]
            )
            _chart_layout(fig_donut, height=265, show_legend=True)
            st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

    with col_trend:
        with st.container(border=True, height="stretch"):
            st.html('<p class="ps-section-title">Fraud Detection Overview</p>')
            daily = (
                df.groupby("date")
                .agg(total=("is_fraud", "count"), flagged=("is_fraud", "sum"))
                .reset_index()
            )
            fig_overview = go.Figure()
            fig_overview.add_trace(
                go.Scatter(
                    x=daily["date"],
                    y=daily["total"],
                    mode="lines",
                    name="Total Transactions",
                    line=dict(color=COLOR_PRIMARY, width=2),
                    fill="tozeroy",
                    fillcolor="rgba(54, 183, 165, 0.12)",
                    hovertemplate="%{x|%b %d, %Y}<br>Total: %{y:,}<extra></extra>",
                )
            )
            fig_overview.add_trace(
                go.Scatter(
                    x=daily["date"],
                    y=daily["flagged"],
                    mode="lines",
                    name="Flagged",
                    yaxis="y2",
                    line=dict(color=COLOR_SECONDARY, width=1.6),
                    hovertemplate="%{x|%b %d, %Y}<br>Flagged: %{y:,}<extra></extra>",
                )
            )
            _chart_layout(fig_overview, height=265, show_legend=True, y_title="Transactions")
            fig_overview.update_layout(
                yaxis2=dict(
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    title=dict(text="Flagged", font=dict(color=COLOR_SECONDARY, size=11)),
                    tickfont=dict(color=TEXT_SECONDARY, size=11),
                )
            )
            st.plotly_chart(fig_overview, width="stretch", config={"displayModeBar": False})

    st.space("small")

    with st.container(border=True):
        st.html('<p class="ps-section-title">Recent Transaction Activity</p>')
        recent = df.sort_values("timestamp", ascending=False).head(12).copy()
        table_df = pd.DataFrame(
            {
                "Date & Time": recent["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
                "Transaction ID": recent["transaction_id"].astype(str),
                "Channel": recent["payment_channel"].str.replace("_", " ").str.title(),
                "Device": recent["device_type"].str.title(),
                "Region": recent["is_international"].map({0: "Domestic", 1: "International"}),
                "Amount": recent["transaction_amount"].round(2),
                "Status": recent["is_fraud"].map({0: "Genuine", 1: "Flagged"}),
            }
        )
        st.dataframe(
            table_df,
            hide_index=True,
            width="stretch",
            height=300,
            column_config={
                "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            },
        )


def render_fraud_detection(pipeline, metadata: dict) -> None:
    _page_header(
        "Check Transaction Security",
        "Enter transaction details to identify potential fraud.",
    )

    with st.form("security_check_form", border=False):
        # Section A — Transaction Details
        with st.container(border=True):
            _group_header("A", "Transaction Details")
            a1, a2 = st.columns(2, gap="medium")
            with a1:
                transaction_time = st.text_input(
                    "Transaction Time",
                    value="2026-12-19 14:30:00",
                    placeholder="YYYY-MM-DD HH:MM:SS",
                    help="Date and time of the payment (YYYY-MM-DD HH:MM:SS).",
                )
                is_international_label = st.selectbox(
                    "International Transaction",
                    options=["No (Domestic)", "Yes (International)"],
                    index=0,
                    help="Select whether the payment crosses borders.",
                )
            with a2:
                transaction_amount = st.number_input(
                    "Transaction Amount",
                    min_value=0.0,
                    value=1850.0,
                    step=100.0,
                    format="%.2f",
                    help="Payment amount in currency units.",
                )

        # Section B — Risk Information
        with st.container(border=True):
            _group_header("B", "Risk Information")
            b1, b2 = st.columns(2, gap="medium")
            with b1:
                merchant_risk_score = st.number_input(
                    "Merchant Risk Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.12,
                    step=0.01,
                    format="%.2f",
                    help="Score from 0.00 (low risk) to 1.00 (high risk).",
                )
            with b2:
                ip_risk_score = st.number_input(
                    "IP Risk Score",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.15,
                    step=0.01,
                    format="%.2f",
                    help="Score from 0.00 (low risk) to 1.00 (high risk).",
                )

        # Section C — Transaction Behaviour
        with st.container(border=True):
            _group_header("C", "Transaction Behaviour")
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                txn_count_1h = st.number_input(
                    "Transactions in Last 1 Hour",
                    min_value=0,
                    value=1,
                    step=1,
                    help="Total transactions by this customer in the past hour.",
                )
                geo_distance_from_last_txn = st.number_input(
                    "Geographical Distance (km)",
                    min_value=0.0,
                    value=12.0,
                    step=5.0,
                    format="%.2f",
                    help="Distance from the customer's previous transaction location.",
                )
            with c2:
                failed_txn_count_24h = st.number_input(
                    "Failed Transactions in Last 24 Hours",
                    min_value=0,
                    value=0,
                    step=1,
                    help="Failed payment attempts in the past 24 hours.",
                )
                amount_deviation_from_user_mean = st.number_input(
                    "Amount Deviation from User Mean",
                    value=1500.0,
                    step=100.0,
                    format="%.2f",
                    help="Difference from the customer's usual transaction amount.",
                )

        btn_col, _ = st.columns([1, 2])
        with btn_col:
            submitted = st.form_submit_button(
                "Analyze Transaction",
                type="primary",
                width="stretch",
            )

    if not submitted:
        return

    payload = {
        "transaction_time": transaction_time.strip(),
        "transaction_amount": transaction_amount,
        "merchant_risk_score": merchant_risk_score,
        "ip_risk_score": ip_risk_score,
        "is_international": 1 if is_international_label.startswith("Yes") else 0,
        "txn_count_1h": int(txn_count_1h),
        "failed_txn_count_24h": int(failed_txn_count_24h),
        "geo_distance_from_last_txn": geo_distance_from_last_txn,
        "amount_deviation_from_user_mean": amount_deviation_from_user_mean,
    }

    try:
        result = model.predict_transaction(payload, pipeline, metadata)
    except ValueError as err:
        st.error(str(err), icon=":material/error:")
        return

    is_fraud = result["prediction"] == 1
    prob_pct = result["fraud_probability"] * 100
    risk_level = result["risk_level"]
    factors = [_plain_risk_factor(r) for r in result["risk_indicators"]]

    card_cls = "ps-result-fraud" if is_fraud else "ps-result-genuine"
    badge_cls = "ps-status-fraud" if is_fraud else "ps-status-genuine"
    badge_text = "Flagged" if is_fraud else "Safe"
    heading = "Potential Fraud Detected" if is_fraud else "Genuine Transaction"
    message = (
        "This transaction requires attention."
        if is_fraud
        else "This transaction appears to be safe."
    )
    decision_color = COLOR_DANGER if is_fraud else COLOR_SUCCESS
    level_color = (
        COLOR_DANGER
        if risk_level == "Critical"
        else (COLOR_SECONDARY if risk_level in ("Medium", "High") else TEXT_PRIMARY)
    )

    st.html(
        f"""
        <div class="ps-result-card {card_cls}">
            <div class="ps-status-badge {badge_cls}">● {badge_text}</div>
            <h2 class="ps-result-heading">{heading}</h2>
            <p class="ps-result-message">{message}</p>
            <div class="ps-result-stats">
                <div class="ps-stat-tile">
                    <div class="ps-stat-label">Status</div>
                    <div class="ps-stat-value" style="color: {decision_color};">{badge_text}</div>
                </div>
                <div class="ps-stat-tile">
                    <div class="ps-stat-label">Estimated Risk Probability</div>
                    <div class="ps-stat-value" style="color: {decision_color};">{prob_pct:.1f}%</div>
                </div>
                <div class="ps-stat-tile">
                    <div class="ps-stat-label">Risk Level</div>
                    <div class="ps-stat-value" style="color: {level_color};">{risk_level}</div>
                </div>
            </div>
            <p class="ps-note">This estimate is based on historical transaction patterns and should support, not replace, standard review.</p>
        </div>
        """
    )

    with st.container(border=True):
        st.html('<p class="ps-section-title">Risk Indicators</p>')
        if factors:
            for item in factors:
                st.markdown(f"- {item}")
        else:
            st.markdown("- No unusual risk indicators were found for this transaction.")


def render_analytics(df: pd.DataFrame) -> None:
    _page_header(
        "Transaction Analytics",
        "Understand your transaction patterns.",
    )

    row1_col1, row1_col2 = st.columns(2, gap="medium")

    with row1_col1:
        with st.container(border=True, height="stretch"):
            st.html('<p class="ps-section-title">Genuine vs Fraudulent Distribution</p>')
            counts = (
                df["status_label"]
                .value_counts()
                .reindex(["Genuine", "Fraudulent"])
                .reset_index()
            )
            counts.columns = ["Status", "Count"]
            counts["Percent"] = (counts["Count"] / len(df)) * 100
            fig_dist = go.Figure(
                data=[
                    go.Bar(
                        x=counts["Status"],
                        y=counts["Count"],
                        marker_color=[COLOR_SUCCESS, COLOR_DANGER],
                        text=counts.apply(
                            lambda r: f"{int(r['Count']):,} ({r['Percent']:.2f}%)", axis=1
                        ),
                        textposition="outside",
                        textfont=dict(color=TEXT_PRIMARY, size=11),
                        cliponaxis=False,
                        hovertemplate="%{x}: %{y:,}<extra></extra>",
                    )
                ]
            )
            _chart_layout(
                fig_dist,
                height=285,
                show_legend=False,
                x_title="Transaction Type",
                y_title="Transactions",
            )
            fig_dist.update_yaxes(range=[0, counts["Count"].max() * 1.16])
            st.plotly_chart(fig_dist, width="stretch", config={"displayModeBar": False})

    with row1_col2:
        with st.container(border=True, height="stretch"):
            st.html('<p class="ps-section-title">Transaction Amount Analysis</p>')
            cap = float(df["transaction_amount"].quantile(0.99))
            sample = df[df["transaction_amount"] <= cap]
            fig_amt = px.histogram(
                sample,
                x="transaction_amount",
                color="status_label",
                nbins=32,
                barmode="overlay",
                histnorm="percent",
                opacity=0.68,
                color_discrete_map={"Genuine": COLOR_PRIMARY, "Fraudulent": COLOR_DANGER},
                labels={"transaction_amount": "Amount ($)", "status_label": ""},
            )
            fig_amt.update_traces(marker_line_width=0)
            _chart_layout(
                fig_amt,
                height=285,
                show_legend=True,
                x_title="Transaction Amount ($)",
                y_title="Share (%)",
            )
            fig_amt.update_layout(legend_title_text="")
            st.plotly_chart(fig_amt, width="stretch", config={"displayModeBar": False})

    st.space("small")

    row2_col1, row2_col2 = st.columns(2, gap="medium")

    with row2_col1:
        with st.container(border=True, height="stretch"):
            st.html('<p class="ps-section-title">Merchant Risk Analysis</p>')
            m_bins = pd.cut(
                df["merchant_risk_score"],
                bins=[0.0, 0.15, 0.25, 0.35, 0.50, 1.0],
                labels=["0.00–0.15", "0.15–0.25", "0.25–0.35", "0.35–0.50", "0.50–1.00"],
                include_lowest=True,
            )
            m_stats = (
                df.groupby(m_bins, observed=True)["is_fraud"]
                .mean()
                .mul(100)
                .reset_index()
            )
            m_stats.columns = ["Band", "Fraud Rate"]
            fig_merch = go.Figure(
                data=[
                    go.Bar(
                        x=m_stats["Band"].astype(str),
                        y=m_stats["Fraud Rate"],
                        marker_color=COLOR_SECONDARY,
                        text=m_stats["Fraud Rate"].map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                        textfont=dict(color=TEXT_PRIMARY, size=11),
                        cliponaxis=False,
                        hovertemplate="Score %{x}<br>Fraud Rate: %{y:.2f}%<extra></extra>",
                    )
                ]
            )
            _chart_layout(
                fig_merch,
                height=285,
                show_legend=False,
                x_title="Merchant Risk Score",
                y_title="Fraud Rate (%)",
            )
            fig_merch.update_yaxes(range=[0, m_stats["Fraud Rate"].max() * 1.24])
            st.plotly_chart(fig_merch, width="stretch", config={"displayModeBar": False})

    with row2_col2:
        with st.container(border=True, height="stretch"):
            st.html('<p class="ps-section-title">IP Risk Analysis</p>')
            ip_bins = pd.cut(
                df["ip_risk_score"],
                bins=[0.0, 0.15, 0.25, 0.40, 0.55, 1.0],
                labels=["0.00–0.15", "0.15–0.25", "0.25–0.40", "0.40–0.55", "0.55–1.00"],
                include_lowest=True,
            )
            ip_stats = (
                df.groupby(ip_bins, observed=True)["is_fraud"]
                .mean()
                .mul(100)
                .reset_index()
            )
            ip_stats.columns = ["Band", "Fraud Rate"]
            fig_ip = go.Figure(
                data=[
                    go.Bar(
                        x=ip_stats["Band"].astype(str),
                        y=ip_stats["Fraud Rate"],
                        marker_color=COLOR_PRIMARY,
                        text=ip_stats["Fraud Rate"].map(lambda v: f"{v:.2f}%"),
                        textposition="outside",
                        textfont=dict(color=TEXT_PRIMARY, size=11),
                        cliponaxis=False,
                        hovertemplate="Score %{x}<br>Fraud Rate: %{y:.2f}%<extra></extra>",
                    )
                ]
            )
            _chart_layout(
                fig_ip,
                height=285,
                show_legend=False,
                x_title="IP Risk Score",
                y_title="Fraud Rate (%)",
            )
            fig_ip.update_yaxes(range=[0, ip_stats["Fraud Rate"].max() * 1.24])
            st.plotly_chart(fig_ip, width="stretch", config={"displayModeBar": False})


def main() -> None:
    _inject_styles()
    pipeline, metadata = get_security_engine()
    page = render_sidebar()

    if page == "Overview":
        render_overview(get_transactions())
    elif page == "Fraud Detection":
        render_fraud_detection(pipeline, metadata)
    elif page == "Analytics":
        render_analytics(get_transactions())


if __name__ == "__main__":
    main()
