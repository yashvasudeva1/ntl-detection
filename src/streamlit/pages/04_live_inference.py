"""
04_live_inference.py - TPDDL NTL Detection Portal · Live Inference

Upload a CSV of consumer meter readings and receive a ranked enforcement
hit-list with risk tiers, probabilities, and a downloadable report.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Resolve project imports ────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _theme import (  # noqa: E402
    FEATURE_COLS,
    MODELS_DIR,
    inject_css,
    load_threshold,
    page_header,
    sidebar_branding,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Live Inference · TPDDL NTL",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

_BLUE  = "#3273C0"
_RED   = "#EF4444"
_GREEN = "#10B981"

_PLOTLY_BASE = dict(
    font_family="Inter, sans-serif",
    font_color="#111827",
    paper_bgcolor="white",
    plot_bgcolor="#f5f6f8",
    margin=dict(l=10, r=10, t=40, b=10),
)

# Reusable axis/legend overrides so all text stays black on white backgrounds
_AXIS_STYLE   = dict(color="#111827", tickfont=dict(color="#111827", family="Inter, sans-serif"))
_LEGEND_STYLE = dict(font=dict(color="#111827", family="Inter, sans-serif"))


def _apply_text_styles(fig: go.Figure) -> go.Figure:
    """Force all text in a Plotly figure to be explicitly black."""
    fig.update_layout(
        **_PLOTLY_BASE,
        xaxis=_AXIS_STYLE,
        yaxis=_AXIS_STYLE,
        legend=_LEGEND_STYLE,
        title_font=dict(color="#111827", family="Inter, sans-serif"),
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


# ── Risk tier logic ────────────────────────────────────────────────────────────

def assign_risk_tier(prob: float, threshold: float) -> str:
    """
    Three-tier risk classification:
      High   - probability >= threshold + 0.15
      Medium - probability >= threshold
      Low    - probability <  threshold
    """
    if prob >= threshold + 0.15:
        return "High"
    elif prob >= threshold:
        return "Medium"
    else:
        return "Low"


_TIER_COLOUR = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981"}
_TIER_BADGE  = {
    "High":   '<span class="badge-high">High</span>',
    "Medium": '<span class="badge-medium">Medium</span>',
    "Low":    '<span class="badge-low">Low</span>',
}


# ── Asset loading ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model…")
def load_assets():
    """Load model, scaler, and optimal threshold from the models/ directory."""
    try:
        from skops.io import load as skops_load, get_untrusted_types

        model_path    = MODELS_DIR / "logistic_regression.skops"
        trusted_types = get_untrusted_types(file=model_path)
        model = skops_load(model_path, trusted=trusted_types)

        scaler_path = (
            MODELS_DIR / "feature_scaler.joblib"
            if (MODELS_DIR / "feature_scaler.joblib").exists()
            else MODELS_DIR / "scaler.joblib"
        )
        scaler    = joblib.load(scaler_path)
        threshold = load_threshold()
        return model, scaler, threshold

    except Exception as exc:
        st.error(f"Failed to load model artifacts from `{MODELS_DIR}`: {exc}")
        st.stop()


# ── Demo dataset generator ─────────────────────────────────────────────────────

def generate_demo_dataset(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic consumer dataset for demonstration.

    Produces a mix of normal consumers (~85%) and theft-pattern consumers (~15%)
    with plausible meter signal values based on the TPDDL dataset distribution.
    """
    rng = np.random.default_rng(seed)

    n_theft  = int(n * 0.15)
    n_normal = n - n_theft

    def _normal_block(size: int) -> dict:
        return {
            "units_consumed":                  rng.normal(350, 80, size).clip(50, 900),
            "connected_load_kw":               rng.normal(5.0, 1.5, size).clip(1.0, 15.0),
            "load_factor":                     rng.normal(0.55, 0.12, size).clip(0.1, 0.95),
            "power_factor_average":            rng.normal(0.88, 0.05, size).clip(0.6, 1.0),
            "zero_consumption_days":           rng.integers(0, 4, size).astype(float),
            "sudden_consumption_drop_percent": rng.normal(5, 4, size).clip(0, 30),
            "magnetic_interference_events":    rng.integers(0, 2, size).astype(float),
            "reverse_current_events":          rng.integers(0, 1, size).astype(float),
            "meter_cover_open_events":         rng.integers(0, 1, size).astype(float),
            "neutral_disturbance_events":      rng.integers(0, 2, size).astype(float),
            "voltage_anomaly_events":          rng.integers(0, 3, size).astype(float),
            "communication_failure_events":    rng.integers(0, 2, size).astype(float),
        }

    def _theft_block(size: int) -> dict:
        return {
            "units_consumed":                  rng.normal(130, 60, size).clip(10, 400),
            "connected_load_kw":               rng.normal(7.0, 2.0, size).clip(2.0, 18.0),
            "load_factor":                     rng.normal(0.25, 0.10, size).clip(0.05, 0.60),
            "power_factor_average":            rng.normal(0.72, 0.10, size).clip(0.4, 0.95),
            "zero_consumption_days":           rng.integers(5, 20, size).astype(float),
            "sudden_consumption_drop_percent": rng.normal(45, 20, size).clip(10, 95),
            "magnetic_interference_events":    rng.integers(2, 8, size).astype(float),
            "reverse_current_events":          rng.integers(1, 5, size).astype(float),
            "meter_cover_open_events":         rng.integers(1, 6, size).astype(float),
            "neutral_disturbance_events":      rng.integers(2, 7, size).astype(float),
            "voltage_anomaly_events":          rng.integers(3, 10, size).astype(float),
            "communication_failure_events":    rng.integers(2, 8, size).astype(float),
        }

    normal_data = _normal_block(n_normal)
    theft_data  = _theft_block(n_theft)

    rows = []
    for i in range(n_normal):
        rows.append({col: normal_data[col][i] for col in FEATURE_COLS})
    for i in range(n_theft):
        rows.append({col: theft_data[col][i] for col in FEATURE_COLS})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df.round(2)


# ── Inference logic ────────────────────────────────────────────────────────────

def run_inference(df: pd.DataFrame, model, scaler, threshold: float) -> pd.DataFrame:
    """
    Validate, scale, predict, and annotate the input dataframe.
    Returns a copy with Risk Probability, Risk Tier, and NTL Flag columns,
    sorted descending by probability.
    """
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: **{', '.join(missing)}**")
        st.info(f"Expected columns: `{', '.join(FEATURE_COLS)}`")
        st.stop()

    X          = df[FEATURE_COLS].copy()
    X_scaled   = scaler.transform(X)
    probs      = model.predict_proba(X_scaled)[:, 1]
    flags      = (probs >= threshold).astype(int)
    risk_tiers = [assign_risk_tier(p, threshold) for p in probs]

    result = df.copy()
    result["Risk Probability"] = np.round(probs, 4)
    result["Risk Tier"]        = risk_tiers
    result["NTL Flag"]         = flags
    result = result.sort_values("Risk Probability", ascending=False).reset_index(drop=True)
    result.index = result.index + 1  # 1-based rank
    return result


# ── Chart helpers ──────────────────────────────────────────────────────────────

def chart_tier_breakdown(df_results: pd.DataFrame) -> go.Figure:
    counts = df_results["Risk Tier"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color=[_TIER_COLOUR[t] for t in counts.index],
        marker_line_width=0,
        text=counts.values,
        textposition="outside",
        textfont=dict(color="#111827"),
    ))
    fig.update_layout(
        title="Consumers by Risk Tier",
        xaxis_title="Risk Tier",
        yaxis_title="Count",
    )
    return _apply_text_styles(fig)


def chart_probability_histogram(df_results: pd.DataFrame, threshold: float) -> go.Figure:
    fig = px.histogram(
        df_results,
        x="Risk Probability",
        color="Risk Tier",
        nbins=50,
        barmode="overlay",
        opacity=0.8,
        color_discrete_map=_TIER_COLOUR,
        title="Risk Probability Distribution",
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#6b7280",
        annotation_text=f"Threshold = {threshold:.4f}",
        annotation_font_color="#111827",
    )
    return _apply_text_styles(fig)


def _style_tier(val: str) -> str:
    colour_map = {"High": "#fee2e2", "Medium": "#fff7ed", "Low": "#d1fae5"}
    return f"background-color: {colour_map.get(val, 'white')}"


# ── Page ───────────────────────────────────────────────────────────────────────

page_header(
    title="Live Inference",
    subtitle="Tata Power Delhi Distribution Ltd. &nbsp;&mdash;&nbsp; Consumer Risk Scoring &amp; Enforcement Hit-List",
)

model, scaler, default_threshold = load_assets()

# Sidebar
sidebar_branding(threshold=default_threshold)

with st.sidebar:
    st.markdown("**Active Threshold**")
    st.markdown(
        f'<span class="tag tag-blue">{default_threshold:.4f}</span>',
        unsafe_allow_html=True,
    )
    st.caption("Calibrated to >= 65% precision on audit labels")

# ── Main content ───────────────────────────────────────────────────────────────

tab_manual, tab_batch = st.tabs(["Manual Entry", "Batch Upload (CSV)"])

with tab_manual:
    st.markdown('<p class="section-label">Single Consumer Inference</p>', unsafe_allow_html=True)
    st.markdown(
        "<div class='context-block' style='margin-bottom: 1.5rem;'>"
        "Enter the consumer's meter data below to get an instant risk assessment."
        "</div>",
        unsafe_allow_html=True
    )

    with st.form("manual_inference_form"):
        col1, col2, col3 = st.columns(3)
        input_data = {}
        for i, col_name in enumerate(FEATURE_COLS):
            target_col = [col1, col2, col3][i % 3]
            label = col_name.replace("_", " ").title()
            input_data[col_name] = target_col.number_input(label, value=0.0, format="%.2f")

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("Evaluate Consumer Risk", type="primary", use_container_width=True)

    if submitted:
        df_single = pd.DataFrame([input_data])
        df_res = run_inference(df_single, model, scaler, default_threshold)
        row = df_res.iloc[0]

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Prediction Result</p>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        r1.metric("Risk Probability", f"{row['Risk Probability']:.4f}")

        tier_val = row["Risk Tier"]
        tier_html = _TIER_BADGE.get(tier_val, tier_val)

        r2.markdown(
            f"""<div data-testid="stMetric">
                <div data-testid="stMetricLabel">Risk Tier</div>
                <div data-testid="stMetricValue" style="margin-top:0.4rem;">{tier_html}</div>
            </div>""",
            unsafe_allow_html=True,
        )

        flag_status = "Flagged" if row["NTL Flag"] == 1 else "Clear"
        flag_colour = "#991b1b" if row["NTL Flag"] == 1 else "#065f46"
        flag_bg = "#fee2e2" if row["NTL Flag"] == 1 else "#d1fae5"

        r3.markdown(
            f"""<div data-testid="stMetric">
                <div data-testid="stMetricLabel">Enforcement Status</div>
                <div data-testid="stMetricValue" style="margin-top:0.4rem;">
                    <span style="background:{flag_bg}; color:{flag_colour}; padding:4px 10px; border-radius:4px; font-size:1.2rem;">
                        {flag_status}
                    </span>
                </div>
            </div>""",
            unsafe_allow_html=True,
        )


with tab_batch:
    st.markdown('<p class="section-label">Batch Consumer Scoring</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="context-block" style="margin-bottom: 1.5rem;">
            <strong>1.</strong> Prepare a CSV file with the 12 meter-signal feature columns.<br>
            <strong>2.</strong> Upload it using the uploader below, or load the demo dataset to see the system in action.<br>
            <strong>3.</strong> The model will score every consumer and return a ranked hit-list.<br>
            <strong>4.</strong> Download the results as a CSV for field operations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Demo dataset button ────────────────────────────────────────────────────
    col_upload, col_demo = st.columns([3, 1], vertical_alignment="bottom")

    with col_upload:
        uploaded_file = st.file_uploader("Upload Consumer CSV", type=["csv"], key="inference_upload")

    with col_demo:
        demo_clicked = st.button(
            "Load Demo Dataset",
            key="load_demo",
            use_container_width=True,
            help="Generate a synthetic dataset of 200 consumers (15% theft-pattern) to preview the full inference pipeline.",
            type="secondary",
        )

    # Resolve active dataframe: prefer upload, then demo, then nothing
    if "demo_df" not in st.session_state:
        st.session_state["demo_df"] = None

    if demo_clicked:
        st.session_state["demo_df"] = generate_demo_dataset(n=200)
        st.info(
            "Demo dataset loaded: 200 synthetic consumers (approx. 15% theft pattern). "
            "Results below are for demonstration purposes only."
        )

    if uploaded_file is not None:
        # A real file was uploaded - clear any cached demo data
        st.session_state["demo_df"] = None
        try:
            active_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()
        data_source = "uploaded file"
    elif st.session_state["demo_df"] is not None:
        active_df = st.session_state["demo_df"]
        data_source = "demo dataset"
    else:
        active_df = None
        data_source = None

    # ── Show column reference when nothing is loaded ───────────────────────────
    if active_df is None:
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Required CSV Columns</p>', unsafe_allow_html=True)

        col_table, _ = st.columns([2, 1])
        with col_table:
            cols_df = pd.DataFrame({
                "Column": FEATURE_COLS,
                "Description": [
                    "Monthly units consumed (kWh)",
                    "Sanctioned connected load (kW)",
                    "Load factor ratio",
                    "Average power factor",
                    "Days with zero consumption in month",
                    "Sudden percentage drop in consumption",
                    "Magnetic interference event count",
                    "Reverse current event count",
                    "Meter cover tamper event count",
                    "Neutral disturbance event count",
                    "Voltage anomaly event count",
                    "Communication failure event count",
                ],
            })
            st.dataframe(cols_df, use_container_width=True, hide_index=True)

    else:
        # ── Run batch inference ────────────────────────────────────────────────
        with st.spinner("Scoring consumers and generating risk tier hit-list…"):
            df_results = run_inference(active_df, model, scaler, default_threshold)

        # ── KPI strip ──────────────────────────────────────────────────────────
        total_consumers = len(df_results)
        flagged         = int(df_results["NTL Flag"].sum())
        high_risk       = int((df_results["Risk Tier"] == "High").sum())
        medium_risk     = int((df_results["Risk Tier"] == "Medium").sum())
        flag_pct        = flagged / total_consumers * 100 if total_consumers else 0

        k1, k2, k3, k4 = st.columns(4)
        for col, label, val, sub in [
            (k1, "Total Consumers", f"{total_consumers:,}", f"{data_source}"),
            (k2, "Flagged for NTL",  f"{flagged:,}",       f"{flag_pct:.1f} % of batch"),
            (k3, "High Risk",        f"{high_risk:,}",     "immediate priority"),
            (k4, "Medium Risk",      f"{medium_risk:,}",   "scheduled inspection"),
        ]:
            col.markdown(
                f"""<div class="info-card">
                    <div class="info-card-label">{label}</div>
                    <div class="info-card-value">{val}</div>
                    <div class="info-card-sub">{sub}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── Charts ─────────────────────────────────────────────────────────────
        st.markdown('<p class="section-label">Risk Distribution</p>', unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(chart_tier_breakdown(df_results), use_container_width=True)
        with ch2:
            st.plotly_chart(chart_probability_histogram(df_results, default_threshold), use_container_width=True)

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── Results table ──────────────────────────────────────────────────────
        st.markdown('<p class="section-label">Enforcement Hit-List (Ranked by Risk Probability)</p>', unsafe_allow_html=True)

        # Tabs: All / Flagged / High-risk only
        tab_all_res, tab_flagged_res, tab_high_res = st.tabs(["All Consumers", "Flagged Only", "High Risk Only"])

        def _display(df_view: pd.DataFrame) -> None:
            styled = df_view.style.applymap(_style_tier, subset=["Risk Tier"])
            styled = styled.format({"Risk Probability": "{:.4f}"})
            st.dataframe(styled, use_container_width=True)

        with tab_all_res:
            _display(df_results)

        with tab_flagged_res:
            df_flagged = df_results[df_results["NTL Flag"] == 1]
            if df_flagged.empty:
                st.info("No consumers flagged at the current threshold.")
            else:
                _display(df_flagged)

        with tab_high_res:
            df_high = df_results[df_results["Risk Tier"] == "High"]
            if df_high.empty:
                st.info("No consumers in the High risk tier.")
            else:
                _display(df_high)

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # ── Download ───────────────────────────────────────────────────────────
        st.markdown('<p class="section-label">Export Results</p>', unsafe_allow_html=True)

        csv_bytes = df_results.to_csv(index=True, index_label="Rank").encode("utf-8")
        st.download_button(
            label="Download Full Results (CSV)",
            data=csv_bytes,
            file_name="ntl_predictions_ranked.csv",
            mime="text/csv",
            key="download_full",
        )

        flagged_only_bytes = df_results[df_results["NTL Flag"] == 1].to_csv(
            index=True, index_label="Rank"
        ).encode("utf-8")
        st.download_button(
            label="Download Flagged Consumers Only (CSV)",
            data=flagged_only_bytes,
            file_name="ntl_flagged_consumers.csv",
            mime="text/csv",
            key="download_flagged",
        )