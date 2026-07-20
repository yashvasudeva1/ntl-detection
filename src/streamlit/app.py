"""
app.py - TPDDL NTL Detection Portal · Home Page

Entry point for the multi-page Streamlit application.
Displays a branded overview with live KPI cards sourced from the latest
MLflow run and the models/ directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import streamlit as st

# ── Must be first Streamlit call ───────────────────────────────────────────────
st.set_page_config(
    page_title="TPDDL NTL Detection Portal",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Local imports after set_page_config
from _theme import (  # noqa: E402
    BENCHMARK_EXPERIMENT,
    FIGURES_DIR,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    PROJECT_ROOT,
    inject_css,
    load_threshold,
    page_header,
    sidebar_branding,
)

inject_css()

# ── Live KPI helpers ───────────────────────────────────────────────────────────

@st.cache_data(ttl=120, show_spinner=False)
def _fetch_best_run_metrics() -> dict[str, float]:
    """
    Return metrics from the top Logistic Regression run in the benchmarking
    experiment (ranked by test_pr_auc).  Falls back to hard-coded values if
    MLflow is unavailable.
    """
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        exp = mlflow.get_experiment_by_name(BENCHMARK_EXPERIMENT)
        if exp is None:
            raise RuntimeError("Experiment not found")

        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="tags.`mlflow.runName` = 'Logistic Regression'",
            order_by=["metrics.test_pr_auc DESC"],
            max_results=1,
        )

        if runs.empty:
            # Fall back: any run sorted by PR-AUC
            runs = mlflow.search_runs(
                experiment_ids=[exp.experiment_id],
                order_by=["metrics.test_pr_auc DESC"],
                max_results=1,
            )

        if runs.empty:
            raise RuntimeError("No runs found")

        row = runs.iloc[0]
        return {
            k.replace("metrics.", ""): float(v)
            for k, v in row.items()
            if k.startswith("metrics.") and v == v  # drop NaN
        }

    except Exception:
        # Graceful fallback - still shows something meaningful
        return {}


def _get_kpi_values() -> tuple[str, str, str, str, str]:
    """
    Returns (precision_str, recall_str, pr_auc_str, threshold_str, run_id_str).
    Threshold always comes from the file (authoritative). Other metrics come
    from MLflow if available, else show '-'.
    """
    threshold = load_threshold()
    metrics = _fetch_best_run_metrics()

    precision = f"{metrics.get('test_precision', 0):.1%}" if metrics else "-"
    recall    = f"{metrics.get('test_recall',    0):.1%}" if metrics else "-"
    pr_auc    = f"{metrics.get('test_pr_auc',    0):.4f}" if metrics else "-"
    thresh    = f"{threshold:.4f}"

    return precision, recall, pr_auc, thresh


# ── Page Header ────────────────────────────────────────────────────────────────
page_header(
    title="TPDDL Non-Technical Loss Detection Portal",
    subtitle=(
        "Tata Power Delhi Distribution Ltd. &nbsp;&mdash;&nbsp;"
        "AI-assisted electricity theft detection &nbsp;&mdash;&nbsp;"
        "Logistic Regression &nbsp;&middot;&nbsp; MLflow Experiment: "
        f"<code style=\"background:#f3f4f6; color:#3273C0; padding:1px 6px;"
        f" border-radius:3px; font-size:0.82rem\">{BENCHMARK_EXPERIMENT}</code>"
    ),
)

# ── KPI Row ────────────────────────────────────────────────────────────────────
precision_str, recall_str, pr_auc_str, thresh_str = _get_kpi_values()

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-label">Test Precision</div>
            <div class="info-card-value">{precision_str}</div>
            <div class="info-card-sub">Target: 65 % &mdash; evaluated on audit ground truth</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-label">Test Recall</div>
            <div class="info-card-value">{recall_str}</div>
            <div class="info-card-sub">Near-complete theft coverage</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-label">Test PR-AUC</div>
            <div class="info-card-value">{pr_auc_str}</div>
            <div class="info-card-sub">Evaluated on audit ground truth</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-label">Optimal Threshold</div>
            <div class="info-card-value">{thresh_str}</div>
            <div class="info-card-sub">Calibrated to 65 % precision floor</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── About & Navigation ─────────────────────────────────────────────────────────
left, right = st.columns([3, 2])

with left:
    st.markdown('<p class="section-label">About This Portal</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="context-block">
            This portal provides end-to-end intelligence for the NTL detection pipeline.
            Navigate through the pages using the sidebar to access data exploration,
            model diagnostics, MLflow experiment comparison, and live inference.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Navigation</p>', unsafe_allow_html=True)
    st.markdown(
        """
        <table class="nav-table">
            <thead><tr><th>Page</th><th>Purpose</th></tr></thead>
            <tbody>
                <tr><td><strong>Home</strong></td><td>Project overview and model summary</td></tr>
                <tr><td><strong>Data Explorer</strong></td><td>EDA - distributions, correlations, theft patterns</td></tr>
                <tr><td><strong>Model Intelligence</strong></td><td>Coefficients, PR/ROC curves, threshold analysis</td></tr>
                <tr><td><strong>Experiment Tracker</strong></td><td>All 15 models logged in MLflow, compared</td></tr>
                <tr><td><strong>Live Inference</strong></td><td>Upload meter data - get a ranked enforcement hit-list</td></tr>
            </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )

with right:
    st.markdown('<p class="section-label">Model Card</p>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="info-card" style="border-top-color: #111827;">
            <table style="width:100%; font-size:0.84rem; border-collapse:collapse;">
                <tr><td style="padding:5px 0; color:#9ca3af; width:46%">Algorithm</td>
                    <td style="color:#111827; font-weight:600">Logistic Regression (L2)</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Solver</td>
                    <td style="color:#111827">lbfgs</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">C (Regularisation)</td>
                    <td style="color:#111827">1.0</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Class Weight</td>
                    <td style="color:#111827">balanced</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Max Iterations</td>
                    <td style="color:#111827">1000</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Features</td>
                    <td style="color:#111827">12 meter signals</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Training Labels</td>
                    <td style="color:#111827">Noisy recorded labels</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Evaluation Labels</td>
                    <td style="color:#111827">Audit ground truth</td></tr>
                <tr><td style="padding:5px 0; color:#9ca3af">Optimal Threshold</td>
                    <td style="color:#111827; font-weight:600">{thresh_str}</td></tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Business Context ───────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Business Context</p>', unsafe_allow_html=True)

b1, b2, b3 = st.columns(3)

with b1:
    st.markdown(
        """
        <div class="context-block" style="border-left-color:#111827">
            <strong>Problem</strong><br><br>
            Non-Technical Losses (NTL) - electricity theft, meter tampering, and billing fraud -
            cost Indian DISCOMs billions annually. TPDDL needs high-precision detection to
            direct limited field crews efficiently.
        </div>
        """,
        unsafe_allow_html=True,
    )

with b2:
    st.markdown(
        """
        <div class="context-block" style="border-left-color:#3273C0">
            <strong>KPI: Precision</strong><br><br>
            A dry truck roll (sending field crew to an innocent consumer) wastes Rs.1,500&ndash;5,000
            per visit. The model is threshold-calibrated to achieve at least 65% precision
            as a hard operational constraint.
        </div>
        """,
        unsafe_allow_html=True,
    )

with b3:
    st.markdown(
        """
        <div class="context-block" style="border-left-color:#6b7280">
            <strong>Label Noise Strategy</strong><br><br>
            Training uses recorded (noisy) labels since ground-truth audits are expensive.
            Model quality is measured against the audit trail ground truth &mdash; a realistic
            production evaluation setup.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Sidebar ────────────────────────────────────────────────────────────────────
threshold = load_threshold()
sidebar_branding(threshold=threshold)

with st.sidebar:
    st.markdown("**MLflow Experiment**")
    st.code(BENCHMARK_EXPERIMENT, language=None)