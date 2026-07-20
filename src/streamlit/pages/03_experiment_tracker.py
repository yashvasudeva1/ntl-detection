"""
Page 3 — Experiment Tracker
Compare all 15 models logged in the MLflow NTL_Detection_Benchmarking experiment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import mlflow

st.set_page_config(
    page_title="Experiment Tracker | TPDDL NTL",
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
PROJECT_ROOT  = Path(__file__).resolve().parents[3]
TRACKING_URI  = f"sqlite:///{PROJECT_ROOT / 'src' / 'mlflow.db'}"
TARGET_RUN_ID = "8f1ef9e5611c422da46791179ef5539f"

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


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_all_runs():
    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.get_experiment_by_name("NTL_Detection_Benchmarking")
    if exp is None:
        return pd.DataFrame()
    # Fetch all runs then filter child-only runs in Python
    # (MLflow SQLite backend does not support != in filter_string for tags)
    all_runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    if "tags.mlflow.parentRunId" in all_runs.columns:
        runs = all_runs[all_runs["tags.mlflow.parentRunId"].notna()].copy()
    else:
        runs = all_runs.copy()
    return runs


runs_df = load_all_runs()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div style="flex: 1;">
<p class="page-header-title">Experiment Tracker</p>
    <p class="page-header-sub">
        All 15 models benchmarked in the NTL_Detection_Benchmarking experiment, compared side-by-side.
    </p>
    </div>
    <img src="src\streamlit\pages\Tata_Power-DDL_Logo_JPEG.jpg" height="40" alt="Tata Power">
</div>
""", unsafe_allow_html=True)

if runs_df.empty:
    st.error("No runs found. Check the MLflow database path.")
    st.stop()

# ── Build clean display dataframe ─────────────────────────────────────────────
metric_cols = [c for c in runs_df.columns if c.startswith("metrics.")]
display_df  = runs_df[["run_id", "tags.mlflow.runName"] + metric_cols].copy()
display_df.columns = (
    ["Run ID", "Model"]
    + [c.replace("metrics.", "") for c in metric_cols]
)
display_df["Model"]       = display_df["Model"].fillna("Unknown")
display_df["Selected"]    = display_df["Run ID"] == TARGET_RUN_ID
display_df                = display_df.sort_values("test_pr_auc", ascending=False).reset_index(drop=True)
display_df.insert(0, "Rank", range(1, len(display_df) + 1))

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Leaderboard",
    "Metric Charts",
    "Scatter and Thresholds",
    "Raw Run Data",
])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — Leaderboard
# ══════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<p class="section-label">Model Leaderboard</p>', unsafe_allow_html=True)

    rank_by = st.selectbox(
        "Rank by metric",
        ["test_pr_auc", "test_precision", "test_recall", "test_f1",
         "train_pr_auc", "train_precision", "train_recall", "train_f1"],
    )
    # display_df already has a Rank column; drop it before re-inserting with new sort order
    ranked_df = (
        display_df
        .drop(columns=["Rank"], errors="ignore")
        .sort_values(rank_by, ascending=False)
        .reset_index(drop=True)
    )
    ranked_df.insert(0, "Rank", range(1, len(ranked_df) + 1))

    def highlight_lr(row):
        try:
            is_selected = bool(row["Selected"])
        except (KeyError, TypeError):
            is_selected = False
        try:
            is_top = int(row["Rank"]) == 1
        except (KeyError, TypeError, ValueError):
            is_top = False
        if is_selected:
            return ["background-color: #dbeafe; color: #1d4ed8; font-weight:600"] * len(row)
        if is_top:
            return ["background-color: #f0fdf4; color: #065f46; font-weight:600"] * len(row)
        return [""] * len(row)

    show_cols = [c for c in ["Rank", "Model", "test_pr_auc", "test_precision", "test_recall",
                              "test_f1", "train_pr_auc", "optimal_threshold", "Selected"]
                 if c in ranked_df.columns]
    fmt = {c: "{:.4f}" for c in ranked_df.columns if c not in ["Rank", "Model", "Run ID", "Selected"]}

    st.dataframe(
        ranked_df[show_cols].style.apply(highlight_lr, axis=1).format(fmt, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Blue highlight = Selected model (Logistic Regression). Green = Top ranked model.")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Overfitting Diagnostic (PR-AUC Gap)</p>', unsafe_allow_html=True)

    ov_df = display_df[["Model", "train_pr_auc", "test_pr_auc"]].copy().dropna()
    ov_df["PR-AUC Gap"] = (ov_df["train_pr_auc"] - ov_df["test_pr_auc"]).round(4)
    ov_df["Status"]     = ov_df["PR-AUC Gap"].apply(
        lambda x: "Overfit"    if x > 0.05 else
                  "Borderline" if x > 0.02 else
                  "Healthy"
    )
    ov_df = ov_df.sort_values("PR-AUC Gap", ascending=False)
    st.dataframe(
        ov_df.style.format({"train_pr_auc": "{:.4f}", "test_pr_auc": "{:.4f}", "PR-AUC Gap": "{:+.4f}"}),
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════
# TAB 2 — Metric Charts
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-label">Train vs Test Comparison</p>', unsafe_allow_html=True)

    metrics_map = {
        "PR-AUC":    ("train_pr_auc",    "test_pr_auc"),
        "Precision": ("train_precision", "test_precision"),
        "Recall":    ("train_recall",    "test_recall"),
        "F1-Score":  ("train_f1",        "test_f1"),
    }
    sel = st.selectbox("Select metric", list(metrics_map.keys()))
    tr_col, te_col = metrics_map[sel]

    plot_df = display_df[["Model", "Run ID", tr_col, te_col]].dropna().sort_values(te_col, ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    y = np.arange(len(plot_df))
    w = 0.38

    for i, (_, row) in enumerate(plot_df.iterrows()):
        is_lr = row["Run ID"] == TARGET_RUN_ID
        tr_color = "#3273C0" if not is_lr else "#1a4a8a"
        te_color = "#b0c8e8" if not is_lr else "#d94f3d"
        ax.barh(i - w / 2, row[tr_col], w, color=tr_color, alpha=0.85)
        ax.barh(i + w / 2, row[te_col], w, color=te_color, alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Model"].values)
    ax.set_xlabel(sel)
    ax.set_xlim(0, 1.1)
    ax.set_title(f"Train vs Test {sel} — All Models\n(Dark blue / red = Logistic Regression)")
    ax.grid(axis="x", alpha=0.3, color="#e2e6ea")

    import matplotlib.patches as mpatches
    p1 = mpatches.Patch(color="#3273C0", label="Train")
    p2 = mpatches.Patch(color="#b0c8e8", label="Test")
    ax.legend(handles=[p1, p2], frameon=True, fontsize=9)

    clean_axes(fig, [ax])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Radar Chart — Test Metrics (Top 8 Models)</p>', unsafe_allow_html=True)

    radar_m = ["test_pr_auc", "test_precision", "test_recall", "test_f1"]
    radar_df = display_df[["Model"] + radar_m].dropna().head(8)
    labels   = ["PR-AUC", "Precision", "Recall", "F1"]
    N        = len(labels)
    angles   = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles  += angles[:1]

    fig2, ax2 = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig2.patch.set_facecolor("#ffffff")
    ax2.set_facecolor("#ffffff")

    blues = plt.cm.Blues(np.linspace(0.4, 0.9, len(radar_df)))
    for i, (_, row) in enumerate(radar_df.iterrows()):
        vals  = row[radar_m].tolist() + [row[radar_m[0]]]
        is_lr = row["Model"] == "Logistic Regression"
        color = "#3273C0" if is_lr else blues[i]
        lw    = 2.5 if is_lr else 1.2
        ax2.plot(angles, vals, color=color, linewidth=lw, label=row["Model"])
        ax2.fill(angles, vals, color=color, alpha=0.08 if not is_lr else 0.12)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(labels, fontsize=10, fontweight="bold", color="#111827")
    ax2.set_ylim(0, 1)
    ax2.tick_params(colors="#9ca3af")
    ax2.spines["polar"].set_color("#e2e6ea")
    ax2.grid(color="#e2e6ea", linewidth=0.8)
    ax2.set_title("Test Metrics Radar (Logistic Regression highlighted)",
                  fontweight="bold", color="#111827", pad=20)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8, frameon=True)
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 3 — Scatter and Thresholds
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-label">Precision vs Recall Trade-off</p>', unsafe_allow_html=True)

    x_ax = st.selectbox("X axis", ["test_recall", "test_precision", "test_f1", "test_pr_auc"], index=0)
    y_ax = st.selectbox("Y axis", ["test_precision", "test_recall", "test_f1", "test_pr_auc"], index=0)

    sc_df = display_df[["Model", "Run ID", x_ax, y_ax]].dropna()

    fig3, ax3 = plt.subplots(figsize=(10, 6))
    clean_axes(fig3, [ax3])

    for _, row in sc_df.iterrows():
        is_lr = row["Run ID"] == TARGET_RUN_ID
        ax3.scatter(
            row[x_ax], row[y_ax],
            s=180 if is_lr else 80,
            color="#3273C0" if not is_lr else "#d94f3d",
            edgecolors="#111827" if is_lr else "none",
            linewidths=1.5 if is_lr else 0,
            zorder=5 if is_lr else 3,
        )
        ax3.annotate(
            row["Model"],
            (row[x_ax], row[y_ax]),
            textcoords="offset points", xytext=(6, 4),
            fontsize=8,
            color="#111827" if is_lr else "#9ca3af",
            fontweight="bold" if is_lr else "normal",
        )

    ax3.set_xlabel(x_ax.replace("_", " ").title())
    ax3.set_ylabel(y_ax.replace("_", " ").title())
    ax3.set_title("Model Scatter: Red = Logistic Regression (Selected)")
    ax3.grid(alpha=0.3, color="#e2e6ea")
    plt.tight_layout()
    st.pyplot(fig3, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Optimal Threshold per Model</p>', unsafe_allow_html=True)

    thr_df = display_df[["Model", "Run ID", "optimal_threshold"]].dropna().sort_values("optimal_threshold")

    fig4, ax4 = plt.subplots(figsize=(10, 5))
    bar_c = ["#d94f3d" if rid == TARGET_RUN_ID else "#3273C0"
              for rid in thr_df["Run ID"]]
    bars4 = ax4.barh(thr_df["Model"], thr_df["optimal_threshold"], color=bar_c, alpha=0.85)
    ax4.axvline(0.5, color="#9ca3af", linewidth=1, linestyle="--")
    ax4.bar_label(bars4, fmt="%.3f", padding=4, color="#6b7280", fontsize=8)
    ax4.set_xlabel("Calibrated Threshold")
    ax4.set_title("Optimal Threshold per Model (Red = Logistic Regression)")
    clean_axes(fig4, [ax4])
    plt.tight_layout()
    st.pyplot(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 4 — Raw Run Data
# ══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-label">Raw MLflow Run Data</p>', unsafe_allow_html=True)

    search = st.text_input("Filter by model name")
    filt   = display_df[display_df["Model"].str.contains(search, case=False)] if search else display_df

    num_fmt = {c: "{:.4f}" for c in filt.columns
               if c not in ["Rank", "Model", "Run ID", "Selected"]}
    st.dataframe(filt.style.format(num_fmt, na_rep="—"), use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download All Run Data (CSV)", csv, "mlflow_runs.csv", "text/csv")

    if "start_time" in runs_df.columns:
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Run Timeline</p>', unsafe_allow_html=True)
        tl = runs_df[["tags.mlflow.runName", "start_time", "end_time"]].copy()
        tl.columns = ["Model", "Start", "End"]
        tl = tl.dropna()
        tl["Duration (s)"] = ((tl["End"] - tl["Start"]) / 1e3).round(1)
        st.dataframe(tl.sort_values("Start"), use_container_width=True, hide_index=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0">
        <div style="font-size:1.05rem; font-weight:700; color:#ffffff">TPDDL NTL Portal</div>
        <div style="font-size:0.78rem; color:#6b7280; margin-top:3px">Experiment Tracker</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("**Experiment**")
    st.code("NTL_Detection_Benchmarking", language=None)
    st.markdown("**Models Benchmarked**")
    st.markdown(f"{len(runs_df)} models")
    st.markdown("**Selected Run**")
    st.code("8f1ef9e5... (Logistic Regression)", language=None)
