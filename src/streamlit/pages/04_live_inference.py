"""
Page 4 — Live Inference
Upload consumer meter data CSV and get a ranked enforcement hit-list.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, average_precision_score,
)
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Live Inference | TPDDL NTL",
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
.info-card-sub   { font-size: 0.78rem; color: #6b7280; margin-top: 0.2rem; }

.upload-placeholder {
    text-align: center; padding: 3rem 2rem;
    background: #ffffff; border: 2px dashed #d1d5db;
    border-radius: 6px; margin: 1rem 0;
}
.upload-placeholder-title { font-size: 1rem; font-weight: 600; color: #374151; margin-bottom: 0.5rem; }
.upload-placeholder-sub   { font-size: 0.85rem; color: #9ca3af; }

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


# ── Model and scaler loading ──────────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/model")

    df_main  = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_detection_dataset_10k.csv")
    df_audit = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_label_audit_trail_10k.csv")
    df = pd.merge(df_main, df_audit[["consumer_id", "true_theft_found"]], on="consumer_id")
    X = df[FEATURE_COLS]
    y = df["theft_found"].values
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X_train)
    return model, scaler


with st.spinner("Loading model..."):
    try:
        model, scaler = load_model_and_scaler()
        assets_ok = True
    except Exception as e:
        st.error(f"Asset loading failed: {e}")
        assets_ok = False

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div style="flex: 1;">
<p class="page-header-title">Live Inference</p>
    <p class="page-header-sub">
        Upload consumer meter data to generate a ranked enforcement hit-list
        using the production Logistic Regression model.
    </p>
    </div>
    <img src="src\streamlit\pages\Tata_Power-DDL_Logo_JPEG.jpg" height="40" alt="Tata Power">
</div>
""", unsafe_allow_html=True)

if not assets_ok:
    st.stop()

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0">
        <div style="font-size:1.05rem; font-weight:700; color:#ffffff">TPDDL NTL Portal</div>
        <div style="font-size:0.78rem; color:#6b7280; margin-top:3px">Live Inference</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("**Decision Threshold**")
    threshold = st.slider(
        "P(theft) >= threshold = flagged",
        0.01, 0.99, float(OPTIMAL_THRESH), 0.01,
    )
    st.caption(f"MLflow optimal: {OPTIMAL_THRESH:.4f}")

    st.divider()
    st.markdown("**Risk Tiers**")
    high_thresh   = st.slider("High risk cutoff",   0.50, 0.99, 0.80, 0.01)
    medium_thresh = st.slider("Medium risk cutoff", 0.30, 0.79, float(OPTIMAL_THRESH), 0.01)

    st.divider()
    st.markdown("**Demo Data**")
    if st.button("Load Built-in Test Split"):
        st.session_state["use_builtin"] = True


# ── Input data ────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload Consumer Meter CSV",
    type="csv",
    help=f"Required columns: {', '.join(FEATURE_COLS)}",
)

df_input = None

if uploaded_file:
    df_input = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df_input):,} records from {uploaded_file.name}")
    st.session_state["use_builtin"] = False

elif st.session_state.get("use_builtin", False):
    @st.cache_data
    def get_test_split():
        df_main  = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_detection_dataset_10k.csv")
        df_audit = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_label_audit_trail_10k.csv")
        df = pd.merge(df_main, df_audit[["consumer_id", "true_theft_found"]], on="consumer_id")
        y_rec = df["theft_found"].values
        _, df_test = train_test_split(df, test_size=0.2, stratify=y_rec, random_state=42)
        return df_test.reset_index(drop=True)

    df_input = get_test_split()
    st.info(f"Using built-in test split — {len(df_input):,} records. Ground truth labels available for validation.")

# ── Inference ─────────────────────────────────────────────────────────────────
if df_input is not None:
    missing = [c for c in FEATURE_COLS if c not in df_input.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        st.stop()

    X_raw    = df_input[FEATURE_COLS].copy()
    X_scaled = scaler.transform(X_raw.fillna(X_raw.median()))
    probs    = model.predict_proba(X_scaled)[:, 1]

    df_result = df_input.copy()
    df_result["theft_probability"]     = probs
    df_result["theft_probability_pct"] = (probs * 100).round(1)
    df_result["flagged"]               = probs >= threshold

    def risk_tier(p):
        if p >= high_thresh:    return "High"
        elif p >= medium_thresh: return "Medium"
        else:                    return "Low"

    # probs is a numpy array — use a list comprehension, not .apply()
    df_result["risk_tier"] = [risk_tier(p) for p in probs]

    # ── Summary ───────────────────────────────────────────────────────────────
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Inference Summary</p>', unsafe_allow_html=True)

    n_total   = len(df_result)
    n_flagged = int(df_result["flagged"].sum())
    n_high    = int((probs >= high_thresh).sum())
    n_medium  = int(((probs >= medium_thresh) & (probs < high_thresh)).sum())
    n_low     = int((probs < medium_thresh).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-label">Total Consumers</div>
            <div class="info-card-value">{n_total:,}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-label">Flagged</div>
            <div class="info-card-value">{n_flagged:,}</div>
            <div class="info-card-sub">{n_flagged/n_total*100:.1f}% of total</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="info-card" style="border-top-color:#d94f3d">
            <div class="info-card-label">High Risk</div>
            <div class="info-card-value">{n_high:,}</div>
            <div class="info-card-sub">P(theft) >= {high_thresh:.2f}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="info-card" style="border-top-color:#f59e0b">
            <div class="info-card-label">Medium Risk</div>
            <div class="info-card-value">{n_medium:,}</div>
            <div class="info-card-sub">P(theft) >= {medium_thresh:.2f}</div>
        </div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
        <div class="info-card" style="border-top-color:#16a34a">
            <div class="info-card-label">Low Risk</div>
            <div class="info-card-value">{n_low:,}</div>
            <div class="info-card-sub">P(theft) < {medium_thresh:.2f}</div>
        </div>""", unsafe_allow_html=True)

    # Business estimate
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Business Impact Estimate</p>', unsafe_allow_html=True)

    net_est = int(0.734 * n_flagged * 15000 - 0.266 * n_flagged * 2500)
    bi1, bi2, bi3 = st.columns(3)
    bi1.metric("Est. Revenue Recoverable", f"Rs. {0.734*n_flagged*15000:,.0f}", "at 73.4% precision")
    bi2.metric("Est. Inspection Cost",     f"Rs. {n_flagged*2500:,.0f}",        f"{n_flagged} visits x Rs. 2,500")
    bi3.metric("Net Business Value",       f"Rs. {net_est:,.0f}")

    # Ground truth validation (if using built-in data)
    if "true_theft_found" in df_result.columns:
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Ground Truth Validation</p>', unsafe_allow_html=True)

        gv1, gv2, gv3, gv4 = st.columns(4)
        gv1.metric("Precision (GT)", f"{precision_score(df_result['true_theft_found'], df_result['flagged'], zero_division=0):.4f}")
        gv2.metric("Recall (GT)",    f"{recall_score(df_result['true_theft_found'], df_result['flagged'], zero_division=0):.4f}")
        gv3.metric("F1-Score (GT)",  f"{f1_score(df_result['true_theft_found'], df_result['flagged'], zero_division=0):.4f}")
        gv4.metric("PR-AUC (GT)",    f"{average_precision_score(df_result['true_theft_found'], probs):.4f}")

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Score Distribution and Risk Profile</p>', unsafe_allow_html=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    clean_axes(fig, axes)

    # Histogram
    axes[0].hist(probs, bins=50, color="#3273C0", alpha=0.85, edgecolor="#ffffff", linewidth=0.4)
    axes[0].axvline(threshold,   color="#d94f3d", linewidth=2.5, linestyle="--", label=f"Threshold ({threshold:.2f})")
    axes[0].axvline(high_thresh, color="#f59e0b", linewidth=1.5, linestyle=":",  label=f"High risk ({high_thresh:.2f})")
    axes[0].set_xlabel("Theft Probability"); axes[0].set_ylabel("Count")
    axes[0].legend(frameon=True, fontsize=8)
    axes[0].set_title("Score Distribution")
    axes[0].grid(alpha=0.3, color="#e2e6ea")

    # Risk tier pie
    blues_pie = ["#1a4a8a", "#3273C0", "#b0c8e8"]
    wedges, texts, auts = axes[1].pie(
        [n_high, n_medium, n_low],
        labels=[f"High\n({n_high:,})", f"Medium\n({n_medium:,})", f"Low\n({n_low:,})"],
        autopct="%1.1f%%",
        colors=blues_pie,
        startangle=90,
        textprops={"fontsize": 9, "color": "#111827"},
        wedgeprops={"edgecolor": "#ffffff", "linewidth": 2},
    )
    for at in auts: at.set_fontsize(8)
    axes[1].set_title("Risk Tier Breakdown")

    # Top 15 consumers
    top15 = df_result.nlargest(15, "theft_probability")
    id_col = "consumer_id" if "consumer_id" in top15.columns else top15.index.astype(str)
    id_labels = top15[id_col] if isinstance(id_col, str) else id_col
    bar_c = [
        "#1a4a8a" if p >= high_thresh else "#3273C0" if p >= medium_thresh else "#b0c8e8"
        for p in top15["theft_probability"]
    ]
    b15 = axes[2].barh(range(len(top15)), top15["theft_probability"], color=bar_c, alpha=0.85)
    axes[2].set_yticks(range(len(top15)))
    axes[2].set_yticklabels([str(l)[:14] for l in id_labels], fontsize=7)
    axes[2].set_xlim(0, 1.1)
    axes[2].axvline(threshold, color="#d94f3d", linewidth=1.5, linestyle="--")
    axes[2].bar_label(b15, fmt="%.3f", padding=3, color="#6b7280", fontsize=7)
    axes[2].set_xlabel("Theft Probability")
    axes[2].set_title("Top 15 Highest Risk Consumers")
    axes[2].grid(axis="x", alpha=0.3, color="#e2e6ea")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    # ── Hit-list ──────────────────────────────────────────────────────────────
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Ranked Enforcement Hit-List</p>', unsafe_allow_html=True)

    only_flagged = st.checkbox("Show only flagged consumers", value=True)
    view_df = df_result[df_result["flagged"]] if only_flagged else df_result
    view_df = view_df.sort_values("theft_probability", ascending=False)

    base_cols = ["risk_tier", "theft_probability_pct"] + FEATURE_COLS
    if "consumer_id"    in view_df.columns: base_cols = ["consumer_id"]    + base_cols
    if "consumer_type"  in view_df.columns: base_cols.insert(1, "consumer_type")
    if "area_type"      in view_df.columns: base_cols.append("area_type")
    if "true_theft_found" in view_df.columns: base_cols.append("true_theft_found")
    if "theft_found"    in view_df.columns: base_cols.append("theft_found")
    base_cols = [c for c in base_cols if c in view_df.columns]

    col_sel = st.multiselect("Columns to display", base_cols, default=base_cols[:10])
    if col_sel:
        st.dataframe(view_df[col_sel].reset_index(drop=True), use_container_width=True, hide_index=True)
    else:
        st.dataframe(view_df.reset_index(drop=True), use_container_width=True, hide_index=True)

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Export Results</p>', unsafe_allow_html=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download Full Scored Data",
            df_result.to_csv(index=False).encode("utf-8"),
            "scored_consumers.csv", "text/csv",
        )
    with d2:
        st.download_button(
            "Download Flagged Hit-List",
            df_result[df_result["flagged"]].to_csv(index=False).encode("utf-8"),
            "raid_hitlist.csv", "text/csv",
        )
    with d3:
        st.download_button(
            "Download High Risk Only",
            df_result[probs >= high_thresh].to_csv(index=False).encode("utf-8"),
            "high_risk_only.csv", "text/csv",
        )

    # ── Single consumer check ─────────────────────────────────────────────────
    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Single Consumer Quick Check</p>', unsafe_allow_html=True)

    defaults = {
        "units_consumed": 150.0, "connected_load_kw": 5.0, "load_factor": 0.4,
        "power_factor_average": 0.92, "zero_consumption_days": 2,
        "sudden_consumption_drop_percent": 0.1,
        "magnetic_interference_events": 0, "reverse_current_events": 0,
        "meter_cover_open_events": 0, "neutral_disturbance_events": 0,
        "voltage_anomaly_events": 0, "communication_failure_events": 0,
    }

    with st.form("single_form"):
        form_cols = st.columns(4)
        single_vals = {}
        for i, feat in enumerate(FEATURE_COLS):
            with form_cols[i % 4]:
                single_vals[feat] = st.number_input(
                    feat.replace("_", " ").title(),
                    value=float(defaults[feat]),
                    key=f"sc_{feat}",
                )
        submitted = st.form_submit_button("Predict Risk Score", use_container_width=True)

    if submitted:
        s_df   = pd.DataFrame([single_vals])
        s_sc   = scaler.transform(s_df)
        s_prob = model.predict_proba(s_sc)[0, 1]
        tier   = risk_tier(s_prob)

        sr1, sr2, sr3 = st.columns(3)
        sr1.metric("Theft Probability", f"{s_prob:.4f}  ({s_prob*100:.1f}%)")
        sr2.metric("Risk Tier",         tier)
        sr3.metric("Decision",          "FLAG FOR INSPECTION" if s_prob >= threshold else "CLEAR")

        # Gauge
        fig_g, ax_g = plt.subplots(figsize=(9, 2))
        ax_g.barh([0], [1],      color="#e2e6ea",  height=0.5, alpha=0.8)
        ax_g.barh([0], [s_prob], color="#3273C0" if s_prob < threshold else "#d94f3d",
                  height=0.5, alpha=0.9)
        ax_g.axvline(threshold,    color="#111827", linewidth=2, linestyle="--")
        ax_g.axvline(high_thresh,  color="#9ca3af", linewidth=1.5, linestyle=":")
        ax_g.set_xlim(0, 1); ax_g.set_yticks([])
        ax_g.set_xlabel("Theft Probability")
        ax_g.set_title(f"Risk Score Gauge — P(theft) = {s_prob:.4f}")
        clean_axes(fig_g, [ax_g])
        plt.tight_layout()
        st.pyplot(fig_g, use_container_width=True)

        # Feature contributions
        contributions = model.coef_[0] * s_sc[0]
        contrib_df = pd.DataFrame({
            "Feature":      FEATURE_COLS,
            "Contribution": contributions,
        }).sort_values("Contribution", key=abs, ascending=False)

        st.markdown('<p class="section-label" style="margin-top:1rem">Feature Contributions</p>',
                    unsafe_allow_html=True)
        fig_c, ax_c = plt.subplots(figsize=(10, 4))
        bar_c = ["#3273C0" if v > 0 else "#d94f3d" for v in contrib_df["Contribution"]]
        bars_c = ax_c.barh(contrib_df["Feature"], contrib_df["Contribution"], color=bar_c, alpha=0.85)
        ax_c.axvline(0, color="#9ca3af", linewidth=1, linestyle="--")
        ax_c.bar_label(bars_c, fmt="%+.3f", padding=4, color="#6b7280", fontsize=8)
        ax_c.set_xlabel("Log-Odds Contribution (Coefficient x Scaled Input)")
        ax_c.set_title("Feature Contributions to Score (Blue = increases theft risk)")
        clean_axes(fig_c, [ax_c])
        plt.tight_layout()
        st.pyplot(fig_c, use_container_width=True)

else:
    st.markdown("""
    <div class="upload-placeholder">
        <div class="upload-placeholder-title">No data loaded</div>
        <div class="upload-placeholder-sub">
            Upload a consumer meter CSV file above, or click "Load Built-in Test Split" in the sidebar.
            <br><br>
            Required columns: units_consumed, connected_load_kw, load_factor, power_factor_average,
            zero_consumption_days, sudden_consumption_drop_percent, magnetic_interference_events,
            reverse_current_events, meter_cover_open_events, neutral_disturbance_events,
            voltage_anomaly_events, communication_failure_events
        </div>
    </div>
    """, unsafe_allow_html=True)
