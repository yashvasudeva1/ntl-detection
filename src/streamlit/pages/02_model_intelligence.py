"""
02_model_intelligence.py - TPDDL NTL Detection Portal · Model Intelligence

Deep-dive into the trained Logistic Regression model:
  • Signed coefficient importance bar chart
  • PR curve (Precision-Recall)
  • ROC curve
  • Confusion matrix heatmap
  • Interactive threshold slider showing operational impact
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

# ── Resolve project imports ────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _theme import (  # noqa: E402
    FEATURE_COLS,
    MODELS_DIR,
    RAW_DIR,
    inject_css,
    load_threshold,
    page_header,
    sidebar_branding,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Intelligence · TPDDL NTL",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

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

# Reusable axis/legend style dicts so all text is explicitly black
_AXIS_STYLE   = dict(color="#111827", tickfont=dict(color="#111827", family="Inter, sans-serif"))
_LEGEND_STYLE = dict(font=dict(color="#111827", family="Inter, sans-serif"))


# ── Asset loading ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model artifacts…")
def load_model_assets():
    """
    Load the model, feature scaler, and threshold from the models/ directory.
    The model is loaded via skops (safe format). The scaler is loaded via joblib.
    Returns (model, scaler, threshold).
    """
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
        scaler = joblib.load(scaler_path)

        threshold = load_threshold()
        return model, scaler, threshold

    except Exception as exc:
        logger.exception("Failed to load model assets")
        st.error(f"Could not load model artifacts from `{MODELS_DIR}`: {exc}")
        st.stop()


@st.cache_data(show_spinner="Loading evaluation dataset…")
def load_eval_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load the merged dataset and return (X_test_df, y_recorded, y_true).
    Uses a fixed 80/20 split with random_state=42 to match training.
    Returns X as a DataFrame to preserve feature names for the scaler.
    """
    from sklearn.model_selection import train_test_split

    df_main  = pd.read_csv(RAW_DIR / "ntl_detection_dataset_10k.csv")
    df_audit = pd.read_csv(RAW_DIR / "ntl_label_audit_trail_10k.csv")
    df = pd.merge(df_main, df_audit[["consumer_id", "true_theft_found"]], on="consumer_id")

    X      = df[FEATURE_COLS]       # keep as DataFrame → feature names preserved
    y_rec  = df["theft_found"].values
    y_true = df["true_theft_found"].values

    _, X_test, _, y_rec_test, _, y_true_test = train_test_split(
        X, y_rec, y_true, test_size=0.2, stratify=y_rec, random_state=42
    )
    return X_test, y_rec_test, y_true_test


# ── Chart builders ─────────────────────────────────────────────────────────────

def _styled(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        **_PLOTLY_BASE,
        xaxis=_AXIS_STYLE,
        yaxis=_AXIS_STYLE,
        legend=_LEGEND_STYLE,
        title_font=dict(color="#111827", family="Inter, sans-serif"),
        coloraxis_colorbar=dict(tickfont=dict(color="#111827"), title_font=dict(color="#111827")),
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


def chart_coefficients(model, feature_names: list[str]) -> go.Figure:
    coefs = model.coef_[0]
    idx   = np.argsort(np.abs(coefs))[::-1]
    names = [feature_names[i].replace("_", " ").title() for i in idx]
    vals  = coefs[idx]
    colours = [_RED if v > 0 else _BLUE for v in vals]

    fig = go.Figure(go.Bar(
        x=vals,
        y=names,
        orientation="h",
        marker_color=colours,
        marker_line_width=0,
    ))
    fig.update_layout(
        title="Feature Coefficients (Logistic Regression)",
        xaxis_title="Coefficient Value",
        yaxis_autorange="reversed",
        **_PLOTLY_BASE,
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


def chart_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> go.Figure:
    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rec, y=prec,
        mode="lines",
        name=f"PR Curve (AUC = {pr_auc:.4f})",
        line=dict(color=_BLUE, width=2),
        fill="tozeroy",
        fillcolor="rgba(50,115,192,0.08)",
    ))

    # Mark operating point
    diffs = np.abs(thresholds - threshold)
    op_idx = int(np.argmin(diffs))
    fig.add_trace(go.Scatter(
        x=[rec[op_idx]], y=[prec[op_idx]],
        mode="markers",
        name=f"Threshold = {threshold:.4f}",
        marker=dict(color=_RED, size=12, symbol="diamond"),
    ))
    fig.add_hline(y=0.65, line_dash="dash", line_color="#9ca3af", annotation_text="65% target")

    fig.update_layout(
        title="Precision-Recall Curve (Audit Ground Truth)",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.05],
        legend=dict(orientation="h", y=1.12, font=dict(color="#111827")),
        **_PLOTLY_BASE,
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


def chart_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"ROC Curve (AUC = {roc_auc:.4f})",
        line=dict(color=_GREEN, width=2),
        fill="tozeroy",
        fillcolor="rgba(16,185,129,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color="#9ca3af", dash="dash", width=1),
    ))
    fig.update_layout(
        title="ROC Curve (Audit Ground Truth)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.05],
        legend=dict(orientation="h", y=1.12, font=dict(color="#111827")),
        **_PLOTLY_BASE,
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


def chart_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    cm   = confusion_matrix(y_true, y_pred)
    labs = ["Normal", "Theft"]
    fig  = px.imshow(
        cm,
        text_auto=True,
        x=labs, y=labs,
        color_continuous_scale=[[0, "#dbeafe"], [1, _BLUE]],
        title="Confusion Matrix (Audit Ground Truth)",
        labels=dict(x="Predicted", y="Actual"),
    )
    fig.update_traces(textfont_size=14)
    fig.update_layout(**_PLOTLY_BASE)
    return fig


# ── Page ───────────────────────────────────────────────────────────────────────

page_header(
    title="Model Intelligence",
    subtitle="Tata Power Delhi Distribution Ltd. &nbsp;&mdash;&nbsp; Logistic Regression · Diagnostic Dashboard",
)

model, scaler, default_threshold = load_model_assets()

# Sidebar
sidebar_branding(threshold=default_threshold)
with st.sidebar:
    st.markdown("**Threshold Adjustment**")
    threshold_slider = st.slider(
        "Decision threshold",
        min_value=0.1,
        max_value=0.99,
        value=float(round(default_threshold, 4)),
        step=0.01,
        help="Shift threshold to trade off precision vs recall",
        key="threshold_slider",
    )

# Load eval data
try:
    X_test, y_rec_test, y_true_test = load_eval_data()
except Exception as exc:
    st.error(f"Could not load evaluation data: {exc}")
    st.stop()

# Scale and predict
X_test_scaled = scaler.transform(X_test)
y_prob        = model.predict_proba(X_test_scaled)[:, 1]
y_pred        = (y_prob >= threshold_slider).astype(int)

# ── KPI strip ──────────────────────────────────────────────────────────────────
from sklearn.metrics import precision_score, recall_score, f1_score

prec  = precision_score(y_true_test, y_pred, zero_division=0)
rec   = recall_score(y_true_test, y_pred, zero_division=0)
f1    = f1_score(y_true_test, y_pred, zero_division=0)
prauc = average_precision_score(y_true_test, y_prob)

k1, k2, k3, k4 = st.columns(4)
for col, label, val, sub in [
    (k1, "Precision",  f"{prec:.1%}",  "audit ground truth"),
    (k2, "Recall",     f"{rec:.1%}",   "audit ground truth"),
    (k3, "F1-Score",   f"{f1:.4f}",    "harmonic mean"),
    (k4, "PR-AUC",     f"{prauc:.4f}", "area under PR curve"),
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

# ── Section 1 - Coefficients ───────────────────────────────────────────────────
st.markdown('<p class="section-label">Feature Coefficients</p>', unsafe_allow_html=True)
st.plotly_chart(chart_coefficients(model, FEATURE_COLS), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Section 2 - PR & ROC side-by-side ─────────────────────────────────────────
st.markdown('<p class="section-label">Evaluation Curves (Audit Ground Truth)</p>', unsafe_allow_html=True)
col_pr, col_roc = st.columns(2)
with col_pr:
    st.plotly_chart(chart_pr_curve(y_true_test, y_prob, threshold_slider), use_container_width=True)
with col_roc:
    st.plotly_chart(chart_roc_curve(y_true_test, y_prob), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Section 3 - Confusion Matrix ──────────────────────────────────────────────
st.markdown('<p class="section-label">Confusion Matrix at Current Threshold</p>', unsafe_allow_html=True)
col_cm, col_details = st.columns([1, 1])
with col_cm:
    st.plotly_chart(chart_confusion_matrix(y_true_test, y_pred), use_container_width=True)
with col_details:
    cm = confusion_matrix(y_true_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    st.markdown('<p class="section-label">Operational Breakdown</p>', unsafe_allow_html=True)
    r1, r2 = st.columns(2)
    r1.metric("True Positives (Caught Theft)", tp)
    r2.metric("False Negatives (Missed Theft)", fn)
    r3, r4 = st.columns(2)
    r3.metric("True Negatives (Correct Clear)", tn)
    r4.metric("False Positives (Wasted Raids)", fp)

    est_cost = fp * 3000
    st.markdown(
        f"""
        <div class="context-block" style="margin-top:1rem;">
            At threshold <strong>{threshold_slider:.4f}</strong>, an estimated
            <strong>{fp}</strong> false positive raids at Rs.3,000 avg. cost =
            <strong>Rs.{est_cost:,}</strong> wasted per inspection cycle.
        </div>
        """,
        unsafe_allow_html=True,
    )