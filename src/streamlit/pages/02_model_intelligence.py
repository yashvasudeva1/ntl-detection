"""
Page 2 — Model Intelligence
Deep dive into the Logistic Regression model from MLflow run 8f1ef9e5...
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve,
    roc_curve, auc, confusion_matrix, classification_report,
)
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Model Intelligence | TPDDL NTL",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Shared CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; font-size: 14px; }
.stApp { background-color: #f5f6f8; }
#MainMenu, footer, header { visibility: hidden; }

/* ── Tab bar ── */
div[data-baseweb="tab-list"] {
    background-color: #ffffff !important;
    border-bottom: 2px solid #e2e6ea !important;
    gap: 0 !important;
    padding: 0 !important;
}
button[data-baseweb="tab"] {
    color: #6b7280 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    background: transparent !important;
    border: none !important;
    padding: 0.65rem 1.1rem !important;
}
button[data-baseweb="tab"]:hover {
    color: #3273C0 !important;
    background: #f0f5fb !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #3273C0 !important;
    font-weight: 600 !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #3273C0 !important;
    height: 2px !important;
}
div[data-baseweb="tab-border"] {
    background-color: #e2e6ea !important;
    height: 2px !important;
}

section[data-testid="stSidebar"] { background-color: #1a1a2e; border-right: 1px solid #e2e6ea; }
section[data-testid="stSidebar"] * { color: #c9d1d9 !important; }
[data-testid="stSidebarNav"] span { text-transform: capitalize !important; }

.page-header {
    background-color: #ffffff;
    border-bottom: 3px solid #3273C0;
    padding: 1.4rem 2rem;
    margin-bottom: 1.5rem; display: flex; justify-content: space-between; align-items: center;
}
.page-header-title { font-size: 1.5rem; font-weight: 700; color: #111827; margin: 0; }
.page-header-sub   { font-size: 0.88rem; color: #6b7280; margin: 4px 0 0 0; }

.section-label {
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1.2px; color: #3273C0; margin-bottom: 0.6rem;
}
.section-divider { border: none; border-top: 1px solid #e2e6ea; margin: 1.5rem 0; }

.info-card {
    background: #ffffff; border: 1px solid #e2e6ea;
    border-top: 3px solid #3273C0; border-radius: 4px; padding: 1rem 1.2rem;
}
.info-card-label { font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
                   letter-spacing: 1px; color: #9ca3af; margin-bottom: 0.3rem; }
.info-card-value { font-size: 1.7rem; font-weight: 700; color: #111827; }

/* ── st.metric() widget ── */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-top: 3px solid #3273C0;
    border-radius: 4px;
    padding: 0.9rem 1.1rem;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] span {
    color: #6b7280 !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] p,
[data-testid="stMetricValue"] span {
    color: #111827 !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] p,
[data-testid="stMetricDelta"] span {
    color: #6b7280 !important;
    font-size: 0.78rem !important;
}
[data-testid="stMetricDelta"] svg { fill: #6b7280 !important; }

/* ── Widget labels (slider, radio, selectbox, checkbox, input) ── */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
.stSlider label, .stRadio label, .stSelectbox label, .stMultiSelect label,
.stCheckbox label, .stNumberInput label, .stTextInput label,
.stTextArea label, .stFileUploader label {
    color: #374151 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
.stRadio div[role="radiogroup"] label,
.stRadio div[role="radiogroup"] p { color: #374151 !important; }
.stSelectbox div[data-baseweb="select"] span,
.stMultiSelect div[data-baseweb="select"] span { color: #111827 !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parents[3]
RUN_ID         = "8f1ef9e5611c422da46791179ef5539f"
TRACKING_URI   = f"sqlite:///{PROJECT_ROOT / 'src' / 'mlflow.db'}"
OPTIMAL_THRESH = 0.6725469842344381

FEATURE_COLS = [
    "units_consumed", "connected_load_kw", "load_factor", "power_factor_average",
    "zero_consumption_days", "sudden_consumption_drop_percent",
    "magnetic_interference_events", "reverse_current_events",
    "meter_cover_open_events", "neutral_disturbance_events",
    "voltage_anomaly_events", "communication_failure_events",
]

# ── Chart style helper ────────────────────────────────────────────────────────
def clean_axes(fig, ax_list):
    fig.patch.set_facecolor("#ffffff")
    for ax in ax_list:
        ax.set_facecolor("#ffffff")
        ax.tick_params(colors="#374151", labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor("#e2e6ea")
        ax.title.set_color("#111827")
        ax.title.set_fontweight("bold")
        if ax.get_xlabel():
            ax.xaxis.label.set_color("#6b7280")
        if ax.get_ylabel():
            ax.yaxis.label.set_color("#6b7280")


# ── Asset loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.sklearn.load_model(f"runs:/{RUN_ID}/model")


@st.cache_data
def load_data_split():
    df_main  = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_detection_dataset_10k.csv")
    df_audit = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_label_audit_trail_10k.csv")
    df = pd.merge(df_main, df_audit[["consumer_id", "true_theft_found"]], on="consumer_id")

    X      = df[FEATURE_COLS]
    y_rec  = df["theft_found"].values
    y_true = df["true_theft_found"].values

    X_train, X_test, yr_train, yr_test, yt_train, yt_test = train_test_split(
        X, y_rec, y_true, test_size=0.2, stratify=y_rec, random_state=42
    )
    scaler     = StandardScaler()
    X_train_s  = scaler.fit_transform(X_train)
    X_test_s   = scaler.transform(X_test)
    return X_train_s, X_test_s, yr_train, yr_test, yt_train, yt_test, scaler


with st.spinner("Loading model from MLflow..."):
    try:
        model = load_model()
        X_train_s, X_test_s, yr_train, yr_test, yt_train, yt_test, scaler = load_data_split()
        model_loaded = True
    except Exception as e:
        st.error(f"Could not load model: {e}")
        model_loaded = False

if not model_loaded:
    st.stop()

y_train_prob = model.predict_proba(X_train_s)[:, 1]
y_test_prob  = model.predict_proba(X_test_s)[:, 1]

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div style="flex: 1;">
<p class="page-header-title">Model Intelligence</p>
    <p class="page-header-sub">Logistic Regression &mdash; MLflow Run 8f1ef9e5611c422da46791179ef5539f</p>
    </div>
    <img src="src\streamlit\pages\Tata_Power-DDL_Logo_JPEG.jpg" height="40" alt="Tata Power">
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Model Card",
    "Coefficients",
    "PR and ROC Curves",
    "Threshold Analysis",
    "Confusion Matrix",
    "Full Report",
])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — Model Card
# ══════════════════════════════════════════════════════════════════
with tab1:
    mlflow.set_tracking_uri(TRACKING_URI)
    client  = mlflow.tracking.MlflowClient()
    run     = client.get_run(RUN_ID)
    metrics = run.data.metrics

    st.markdown('<p class="section-label">Hyperparameters</p>', unsafe_allow_html=True)
    params    = model.get_params()
    param_df  = pd.DataFrame({"Parameter": list(params.keys()), "Value": [str(v) for v in params.values()]})
    st.dataframe(param_df, use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Logged Metrics (MLflow)</p>', unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**Train**")
        st.metric("PR-AUC",   f"{metrics['train_pr_auc']:.4f}")
        st.metric("Precision",f"{metrics['train_precision']:.4f}")
        st.metric("Recall",   f"{metrics['train_recall']:.4f}")
        st.metric("F1-Score", f"{metrics['train_f1']:.4f}")
    with m2:
        st.markdown("**Test**")
        st.metric("PR-AUC",   f"{metrics['test_pr_auc']:.4f}")
        st.metric("Precision",f"{metrics['test_precision']:.4f}")
        st.metric("Recall",   f"{metrics['test_recall']:.4f}")
        st.metric("F1-Score", f"{metrics['test_f1']:.4f}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Run Metadata</p>', unsafe_allow_html=True)
    meta_df = pd.DataFrame({
        "Key": ["Run ID", "Run Name", "Experiment", "Status", "User",
                "Artifact URI", "Optimal Threshold"],
        "Value": [
            RUN_ID, run.info.run_name,
            client.get_experiment(run.info.experiment_id).name,
            run.info.status,
            run.data.tags.get("mlflow.user", "—"),
            run.info.artifact_uri,
            f"{metrics['optimal_threshold']:.6f}",
        ],
    })
    st.dataframe(meta_df, use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Train vs Test Comparison (Overfitting Check)</p>', unsafe_allow_html=True)

    split_df = pd.DataFrame({
        "Metric":    ["PR-AUC", "Precision", "Recall", "F1-Score"],
        "Train":     [metrics["train_pr_auc"], metrics["train_precision"],
                      metrics["train_recall"], metrics["train_f1"]],
        "Test":      [metrics["test_pr_auc"],  metrics["test_precision"],
                      metrics["test_recall"],  metrics["test_f1"]],
    })
    split_df["Gap (Train - Test)"] = (split_df["Train"] - split_df["Test"]).round(4)
    split_df["Overfitting?"] = split_df["Gap (Train - Test)"].apply(
        lambda x: "Yes" if x > 0.05 else "No"
    )
    st.dataframe(
        split_df.style.format({
            "Train": "{:.4f}", "Test": "{:.4f}", "Gap (Train - Test)": "{:+.4f}"
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))
    x = np.arange(len(split_df["Metric"]))
    w = 0.35
    ax.bar(x - w / 2, split_df["Train"], w, color="#3273C0", alpha=0.85, label="Train")
    ax.bar(x + w / 2, split_df["Test"],  w, color="#b0c8e8", alpha=0.85, label="Test")
    ax.set_xticks(x)
    ax.set_xticklabels(split_df["Metric"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.legend(frameon=True, fontsize=9)
    for bar in ax.patches:
        ax.annotate(
            f"{bar.get_height():.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center", va="bottom", color="#6b7280", fontsize=8,
            xytext=(0, 3), textcoords="offset points",
        )
    ax.set_title("Train vs Test Performance Comparison")
    clean_axes(fig, [ax])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 2 — Coefficients
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-label">Feature Coefficients (Log-Odds)</p>', unsafe_allow_html=True)

    coefs       = model.coef_[0]
    intercept   = model.intercept_[0]
    odds_ratio  = np.exp(coefs)

    coef_df = pd.DataFrame({
        "Feature":       FEATURE_COLS,
        "Coefficient":   coefs,
        "Odds Ratio":    odds_ratio,
        "|Coefficient|": np.abs(coefs),
        "Direction":     ["Increases theft risk" if c > 0 else "Decreases theft risk" for c in coefs],
    }).sort_values("|Coefficient|", ascending=False)

    st.dataframe(
        coef_df.style
               .format({"Coefficient": "{:+.4f}", "Odds Ratio": "{:.4f}", "|Coefficient|": "{:.4f}"})
               .background_gradient(subset=["Coefficient"], cmap="RdYlGn_r"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"Intercept: {intercept:.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    clean_axes(fig, axes)

    sorted_df  = coef_df.sort_values("Coefficient")
    bar_colors = ["#3273C0" if v > 0 else "#d94f3d" for v in sorted_df["Coefficient"]]
    bars       = axes[0].barh(sorted_df["Feature"], sorted_df["Coefficient"], color=bar_colors, alpha=0.85)
    axes[0].axvline(0, color="#9ca3af", linewidth=1.5, linestyle="--")
    axes[0].bar_label(bars, fmt="%+.3f", padding=4, color="#6b7280", fontsize=8)
    axes[0].set_xlabel("Log-Odds Coefficient")
    axes[0].set_title("Feature Coefficients\n(Blue = increases theft risk, Red = decreases)")

    p1 = mpatches.Patch(color="#3273C0", label="Increases risk")
    p2 = mpatches.Patch(color="#d94f3d", label="Decreases risk")
    axes[0].legend(handles=[p1, p2], frameon=True, fontsize=9)

    or_df       = coef_df.sort_values("Odds Ratio", ascending=False)
    bar_colors2 = ["#3273C0" if v > 1 else "#d94f3d" for v in or_df["Odds Ratio"]]
    bars2       = axes[1].barh(or_df["Feature"], or_df["Odds Ratio"], color=bar_colors2, alpha=0.85)
    axes[1].axvline(1.0, color="#9ca3af", linewidth=1.5, linestyle="--")
    axes[1].bar_label(bars2, fmt="%.3f", padding=4, color="#6b7280", fontsize=8)
    axes[1].set_xlabel("Odds Ratio (exp(coefficient))")
    axes[1].set_title("Odds Ratios\n(>1 increases theft odds, <1 decreases)")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.info(
        "Coefficient > 0: each unit increase in this feature raises the log-odds of theft. "
        "Odds Ratio > 1: multiplies the theft odds by that factor per unit change."
    )


# ══════════════════════════════════════════════════════════════════
# TAB 3 — PR and ROC Curves
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-label">Precision-Recall and ROC Curves (Ground Truth)</p>', unsafe_allow_html=True)

    prec_tr, rec_tr, _ = precision_recall_curve(yt_train, y_train_prob)
    prec_te, rec_te, _ = precision_recall_curve(yt_test,  y_test_prob)
    pr_auc_tr = average_precision_score(yt_train, y_train_prob)
    pr_auc_te = average_precision_score(yt_test,  y_test_prob)

    fpr_tr, tpr_tr, _ = roc_curve(yt_train, y_train_prob)
    fpr_te, tpr_te, _ = roc_curve(yt_test,  y_test_prob)
    roc_auc_tr = auc(fpr_tr, tpr_tr)
    roc_auc_te = auc(fpr_te, tpr_te)

    y_test_pred = (y_test_prob >= OPTIMAL_THRESH).astype(int)
    op_prec     = precision_score(yt_test, y_test_pred, zero_division=0)
    op_rec      = recall_score(yt_test,    y_test_pred, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    clean_axes(fig, axes)

    # PR Curve
    axes[0].plot(rec_tr, prec_tr, color="#3273C0", linewidth=2, label=f"Train  AP = {pr_auc_tr:.3f}")
    axes[0].plot(rec_te, prec_te, color="#111827", linewidth=2, label=f"Test   AP = {pr_auc_te:.3f}")
    axes[0].scatter([op_rec], [op_prec], color="#d94f3d", s=100, zorder=5,
                    label=f"Operating Point  ({op_prec:.3f}, {op_rec:.3f})")
    axes[0].axhline(0.65, color="#9ca3af", linewidth=1, linestyle="--", label="65% precision floor")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim([0, 1]); axes[0].set_ylim([0, 1.05])
    axes[0].legend(frameon=True, fontsize=8)
    axes[0].set_title("Precision-Recall Curve")
    axes[0].grid(alpha=0.3, color="#e2e6ea")

    # ROC Curve
    axes[1].plot(fpr_tr, tpr_tr, color="#3273C0", linewidth=2, label=f"Train  AUC = {roc_auc_tr:.3f}")
    axes[1].plot(fpr_te, tpr_te, color="#111827", linewidth=2, label=f"Test   AUC = {roc_auc_te:.3f}")
    axes[1].plot([0, 1], [0, 1], color="#9ca3af", linewidth=1.5, linestyle="--", label="Random")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(frameon=True, fontsize=8, loc="lower right")
    axes[1].set_title("ROC Curve")
    axes[1].grid(alpha=0.3, color="#e2e6ea")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.caption(
        "The red dot marks the precision/recall at the business-calibrated threshold (0.6725). "
        "All metrics are evaluated against the audit ground truth labels."
    )


# ══════════════════════════════════════════════════════════════════
# TAB 4 — Threshold Analysis
# ══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-label">Threshold Sensitivity Analysis</p>', unsafe_allow_html=True)

    thresh_slider = st.slider(
        "Decision threshold",
        0.01, 0.99, float(OPTIMAL_THRESH), 0.01,
        help="Flag a consumer when P(theft) >= threshold",
    )

    y_custom = (y_test_prob >= thresh_slider).astype(int)
    flagged  = y_custom.sum()

    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    sc1.metric("Precision",     f"{precision_score(yt_test, y_custom, zero_division=0):.3f}")
    sc2.metric("Recall",        f"{recall_score(yt_test, y_custom, zero_division=0):.3f}")
    sc3.metric("F1-Score",      f"{f1_score(yt_test, y_custom, zero_division=0):.3f}")
    sc4.metric("Cases Flagged", f"{flagged:,} / {len(y_custom):,}")
    sc5.metric("Flag Rate",     f"{flagged/len(y_custom)*100:.1f}%")

    # Sweep
    thresholds = np.linspace(0.05, 0.98, 80)
    precs, recs, f1s, flags = [], [], [], []
    for t in thresholds:
        yp = (y_test_prob >= t).astype(int)
        precs.append(precision_score(yt_test, yp, zero_division=0))
        recs.append(recall_score(yt_test,     yp, zero_division=0))
        f1s.append(f1_score(yt_test,          yp, zero_division=0))
        flags.append(yp.sum() / len(yp))

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    clean_axes(fig, axes)

    axes[0].plot(thresholds, precs, color="#3273C0",  linewidth=2, label="Precision")
    axes[0].plot(thresholds, recs,  color="#111827",  linewidth=2, label="Recall")
    axes[0].plot(thresholds, f1s,   color="#6b7280",  linewidth=2, label="F1-Score", linestyle="--")
    axes[0].axvline(thresh_slider,  color="#d94f3d",  linewidth=2,   linestyle="-",  label=f"Selected ({thresh_slider:.2f})")
    axes[0].axvline(OPTIMAL_THRESH, color="#9ca3af",  linewidth=1.5, linestyle=":",  label=f"Optimal ({OPTIMAL_THRESH:.3f})")
    axes[0].axhline(0.65,           color="#9ca3af",  linewidth=1,   linestyle="--", label="65% precision floor", alpha=0.6)
    axes[0].set_xlabel("Threshold"); axes[0].set_ylabel("Score"); axes[0].set_ylim([0, 1.05])
    axes[0].legend(frameon=True, fontsize=8)
    axes[0].set_title("Precision / Recall / F1 vs Threshold")
    axes[0].grid(alpha=0.3, color="#e2e6ea")

    axes[1].plot(thresholds, [f * 100 for f in flags], color="#3273C0", linewidth=2)
    axes[1].axvline(thresh_slider,  color="#d94f3d", linewidth=2,   linestyle="-",  label=f"Selected ({thresh_slider:.2f})")
    axes[1].axvline(OPTIMAL_THRESH, color="#9ca3af", linewidth=1.5, linestyle=":", label=f"Optimal ({OPTIMAL_THRESH:.3f})")
    axes[1].set_xlabel("Threshold"); axes[1].set_ylabel("% Cases Flagged")
    axes[1].legend(frameon=True, fontsize=8)
    axes[1].set_title("Field Crew Workload vs Threshold")
    axes[1].grid(alpha=0.3, color="#e2e6ea")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Threshold Decision Table</p>', unsafe_allow_html=True)

    rows = []
    for t in np.arange(0.30, 0.95, 0.05):
        yp = (y_test_prob >= t).astype(int)
        rows.append({
            "Threshold": round(t, 2),
            "Precision": round(precision_score(yt_test, yp, zero_division=0), 4),
            "Recall":    round(recall_score(yt_test,    yp, zero_division=0), 4),
            "F1-Score":  round(f1_score(yt_test,        yp, zero_division=0), 4),
            "Flagged":   int(yp.sum()),
            "Flag %":    f"{yp.sum()/len(yp)*100:.1f}%",
            "Meets KPI": "Yes" if precision_score(yt_test, yp, zero_division=0) >= 0.65 else "No",
        })
    thr_df = pd.DataFrame(rows)
    st.dataframe(thr_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════
# TAB 5 — Confusion Matrix
# ══════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<p class="section-label">Confusion Matrix (Ground Truth)</p>', unsafe_allow_html=True)

    thresh_cm = st.slider("Threshold", 0.01, 0.99, float(OPTIMAL_THRESH), 0.01, key="cm_thresh")
    split_r   = st.radio("Data split", ["Test", "Train"], horizontal=True)

    y_prob_cm = y_test_prob  if split_r == "Test" else y_train_prob
    y_true_cm = yt_test      if split_r == "Test" else yt_train
    y_pred_cm = (y_prob_cm >= thresh_cm).astype(int)

    cm_vals         = confusion_matrix(y_true_cm, y_pred_cm)
    tn, fp, fn, tp  = cm_vals.ravel()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Positives",  f"{tp:,}")
    m2.metric("False Positives", f"{fp:,}")
    m3.metric("False Negatives", f"{fn:,}")
    m4.metric("True Negatives",  f"{tn:,}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cmap_blue = sns.light_palette("#3273C0", as_cmap=True)

    for i, (data, fmt, title) in enumerate([
        (cm_vals,                          "d",    "Confusion Matrix — Counts"),
        (cm_vals / cm_vals.sum(axis=1, keepdims=True), ".2%", "Confusion Matrix — Row Normalised"),
    ]):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap=cmap_blue,
            xticklabels=["Predicted: Legitimate", "Predicted: Theft"],
            yticklabels=["True: Legitimate", "True: Theft"],
            ax=axes[i], linewidths=2, linecolor="#f5f6f8",
            cbar_kws={"shrink": 0.7},
            annot_kws={"size": 14, "fontweight": "bold", "color": "#111827"},
        )
        axes[i].set_xlabel("Predicted", color="#6b7280", fontsize=10)
        axes[i].set_ylabel("Actual",    color="#6b7280", fontsize=10)
        axes[i].tick_params(colors="#374151", labelsize=9)
        axes[i].set_title(title, fontweight="bold", color="#111827", pad=10)

    fig.patch.set_facecolor("#ffffff")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Business Impact Estimate</p>', unsafe_allow_html=True)

    FP_COST   = 2500
    TP_REWARD = 15000
    net       = tp * TP_REWARD - fp * FP_COST

    bi1, bi2, bi3 = st.columns(3)
    bi1.metric("Revenue Recovered (est.)", f"Rs. {tp * TP_REWARD:,.0f}",  f"{tp} TP x Rs. {TP_REWARD:,}")
    bi2.metric("Inspection Cost (est.)",   f"Rs. {fp * FP_COST:,.0f}",   f"{fp} FP x Rs. {FP_COST:,}")
    bi3.metric("Net Business Value",        f"Rs. {net:,.0f}")


# ══════════════════════════════════════════════════════════════════
# TAB 6 — Full Report
# ══════════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<p class="section-label">Sklearn Classification Report</p>', unsafe_allow_html=True)

    split_cr = st.radio("Data split", ["Test", "Train"], horizontal=True, key="cr_split")
    thresh_cr = st.slider("Threshold", 0.01, 0.99, float(OPTIMAL_THRESH), 0.01, key="cr_thresh")

    y_prob_cr = y_test_prob  if split_cr == "Test" else y_train_prob
    y_true_cr = yt_test      if split_cr == "Test" else yt_train
    y_pred_cr = (y_prob_cr >= thresh_cr).astype(int)

    report    = classification_report(
        y_true_cr, y_pred_cr,
        target_names=["Legitimate", "Theft"],
        output_dict=True,
    )
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.style.format("{:.4f}", na_rep="—"), use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Probability Score Distribution by Class</p>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    for label, color, name in [(0, "#3273C0", "Legitimate"), (1, "#d94f3d", "Theft")]:
        mask = y_true_cr == label
        ax.hist(y_prob_cr[mask], bins=50, alpha=0.6, color=color, density=True, label=name)

    ax.axvline(thresh_cr,    color="#111827", linewidth=2,   linestyle="--", label=f"Selected ({thresh_cr:.2f})")
    ax.axvline(OPTIMAL_THRESH,color="#9ca3af", linewidth=1.5, linestyle=":",  label=f"Optimal ({OPTIMAL_THRESH:.3f})")
    ax.set_xlabel("Predicted Theft Probability")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, fontsize=9)
    ax.set_title(f"Score Distribution by Ground Truth Class — {split_cr} Split")
    ax.grid(alpha=0.3, color="#e2e6ea")
    clean_axes(fig, [ax])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.caption(
        "Well-separated peaks (one near 0, one near 1) indicate a highly discriminative model. "
        "Overlap in the middle represents the zone of uncertainty."
    )

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0">
        <div style="font-size:1.05rem; font-weight:700; color:#ffffff">TPDDL NTL Portal</div>
        <div style="font-size:0.78rem; color:#6b7280; margin-top:3px">Model Intelligence</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("**Run Reference**")
    st.code("8f1ef9e5...", language=None)
    st.markdown("**Optimal Threshold**")
    st.code(f"{OPTIMAL_THRESH:.4f}", language=None)
