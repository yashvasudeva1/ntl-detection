"""
Page 1 — Data Explorer
Full EDA: distributions, class balance, correlations, theft patterns
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

st.set_page_config(
    page_title="Data Explorer | TPDDL NTL",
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
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #3273C0;
    margin-bottom: 0.6rem;
}
.section-divider { border: none; border-top: 1px solid #e2e6ea; margin: 1.5rem 0; }

.info-card {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-top: 3px solid #3273C0;
    border-radius: 4px;
    padding: 1rem 1.2rem;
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
PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURE_COLS = [
    "units_consumed", "connected_load_kw", "load_factor", "power_factor_average",
    "zero_consumption_days", "sudden_consumption_drop_percent",
    "magnetic_interference_events", "reverse_current_events",
    "meter_cover_open_events", "neutral_disturbance_events",
    "voltage_anomaly_events", "communication_failure_events",
]

# ── Matplotlib style ──────────────────────────────────────────────────────────
def apply_style(fig, ax_list):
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


# ── Data ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df_main  = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_detection_dataset_10k.csv")
    df_audit = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "ntl_label_audit_trail_10k.csv")
    df = pd.merge(df_main, df_audit[["consumer_id", "true_theft_found", "label_flipped"]], on="consumer_id")
    return df_main, df_audit, df

df_main, df_audit, df = load_data()

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div style="flex: 1;">
<p class="page-header-title">Data Explorer</p>
    <p class="page-header-sub">Deep-dive into the 10,000-consumer NTL detection dataset</p>
    </div>
    <img src="src\streamlit\pages\Tata_Power-DDL_Logo_JPEG.jpg" height="40" alt="Tata Power">
</div>
""", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────── ─────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dataset Overview",
    "Feature Distributions",
    "Correlations",
    "Theft Profiles",
    "Label Analysis",
])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — Dataset Overview
# ══════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<p class="section-label">Dataset Summary</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-label">Total Records</div>
            <div class="info-card-value">{len(df_main):,}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-label">Total Columns</div>
            <div class="info-card-value">{df_main.shape[1]}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        n_theft = df_main["theft_found"].sum()
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-label">Theft Cases (Recorded)</div>
            <div class="info-card-value">{n_theft:,}
                <span style="font-size:1rem; color:#6b7280">({n_theft/len(df_main)*100:.1f}%)</span>
            </div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-label">Missing Values</div>
            <div class="info-card-value">{df_main.isnull().sum().sum()}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    st.markdown('<p class="section-label">Raw Data Preview</p>', unsafe_allow_html=True)
    n = st.slider("Rows to preview", 5, 50, 10)
    st.dataframe(df_main.head(n), use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Column Statistics</p>', unsafe_allow_html=True)

    col_filter = st.multiselect(
        "Filter columns (blank = all numeric)",
        options=df_main.select_dtypes(include=np.number).columns.tolist(),
        default=FEATURE_COLS,
    )
    chosen = col_filter if col_filter else df_main.select_dtypes(include=np.number).columns.tolist()
    st.dataframe(df_main[chosen].describe().T.style.format("{:.3f}"), use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Column Types</p>', unsafe_allow_html=True)
    dtype_df = pd.DataFrame({
        "Column":   df_main.columns,
        "Dtype":    df_main.dtypes.astype(str).values,
        "Non-Null": df_main.notnull().sum().values,
        "Unique":   df_main.nunique().values,
    })
    st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Categorical Breakdowns</p>', unsafe_allow_html=True)
    cat_col = st.selectbox(
        "Select categorical column",
        ["consumer_type", "tariff_category", "area_type", "meter_type", "billing_status", "theft_type"],
    )
    cat_counts = df_main[cat_col].value_counts().reset_index()
    cat_counts.columns = [cat_col, "count"]

    fig, ax = plt.subplots(figsize=(9, 3.2))
    bar_colors = ["#3273C0" if i == 0 else "#94b8e0" for i in range(len(cat_counts))]
    bars = ax.barh(cat_counts[cat_col], cat_counts["count"], color=bar_colors)
    ax.bar_label(bars, padding=5, color="#6b7280", fontsize=9)
    ax.set_xlabel("Count")
    apply_style(fig, [ax])
    ax.set_title(f"Distribution — {cat_col}")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 2 — Feature Distributions
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-label">Feature Distribution Explorer</p>', unsafe_allow_html=True)

    feat = st.selectbox("Select feature", FEATURE_COLS, key="feat_dist")
    split_by_theft = st.checkbox("Split by theft status (recorded label)", value=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    apply_style(fig, axes)

    palette = {0: "#3273C0", 1: "#d94f3d"}

    if split_by_theft:
        for label, color in palette.items():
            subset = df_main[df_main["theft_found"] == label][feat].dropna()
            axes[0].hist(subset, bins=40, alpha=0.65, color=color,
                         label="Theft" if label else "Legitimate", density=True)
        axes[0].legend(frameon=True, fontsize=9)
    else:
        axes[0].hist(df_main[feat].dropna(), bins=40, color="#3273C0", alpha=0.85, density=True)

    axes[0].set_title(f"Histogram — {feat}")
    axes[0].set_xlabel(feat)
    axes[0].set_ylabel("Density")

    if split_by_theft:
        data_box = [
            df_main[df_main["theft_found"] == 0][feat].dropna().values,
            df_main[df_main["theft_found"] == 1][feat].dropna().values,
        ]
        bp = axes[1].boxplot(data_box, patch_artist=True,
                             medianprops=dict(color="#111827", linewidth=2))
        for patch, color in zip(bp["boxes"], ["#3273C0", "#d94f3d"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[1].set_xticklabels(["Legitimate", "Theft"])
    else:
        axes[1].boxplot(df_main[feat].dropna(), patch_artist=True,
                        boxprops=dict(facecolor="#3273C0", alpha=0.6),
                        medianprops=dict(color="#111827", linewidth=2))

    axes[1].set_title(f"Box Plot — {feat}")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Quick Statistics</p>', unsafe_allow_html=True)

    qs = df_main[feat].describe()
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    sc1.metric("Mean",   f"{qs['mean']:.4g}")
    sc2.metric("Median", f"{df_main[feat].median():.4g}")
    sc3.metric("Std",    f"{qs['std']:.4g}")
    sc4.metric("Min",    f"{qs['min']:.4g}")
    sc5.metric("Max",    f"{qs['max']:.4g}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">All Feature Distributions</p>', unsafe_allow_html=True)

    if st.button("Render Full Feature Grid"):
        fig2, axes2 = plt.subplots(3, 4, figsize=(20, 12))
        axes2 = axes2.flatten()
        for i, col in enumerate(FEATURE_COLS):
            ax = axes2[i]
            for label, color in palette.items():
                subset = df_main[df_main["theft_found"] == label][col].dropna()
                ax.hist(subset, bins=30, alpha=0.6, color=color, density=True,
                        label="Theft" if label else "Legitimate")
            ax.set_title(col.replace("_", " ").title(), fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor("#e2e6ea")
            ax.set_facecolor("#ffffff")
        axes2[0].legend(fontsize=7, frameon=True)
        fig2.patch.set_facecolor("#ffffff")
        fig2.suptitle("Feature Distributions: Theft vs Legitimate",
                       fontsize=14, fontweight="bold", color="#111827", y=1.01)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 3 — Correlations
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-label">Pearson Correlation Heatmap</p>', unsafe_allow_html=True)

    numeric_cols = df_main.select_dtypes(include=np.number).columns.tolist()
    extra = st.multiselect(
        "Add columns to feature set",
        [c for c in numeric_cols if c not in FEATURE_COLS],
        default=["theft_found"],
    )
    corr_cols = FEATURE_COLS + extra
    corr = df_main[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, vmax=0.8, vmin=-0.8, center=0,
        annot=True, fmt=".2f", linewidths=0.5, linecolor="#f5f6f8",
        ax=ax, cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8, "color": "#111827"},
    )
    ax.tick_params(colors="#374151", labelsize=9)
    ax.set_title("Feature Correlation Matrix", fontweight="bold", pad=12, fontsize=13, color="#111827")
    fig.patch.set_facecolor("#ffffff")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    if "theft_found" in corr_cols:
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Top Correlations with theft_found</p>', unsafe_allow_html=True)

        theft_corr = (
            df_main[corr_cols].corr()["theft_found"]
            .drop("theft_found")
            .sort_values(key=abs, ascending=False)
        )

        fig2, ax2 = plt.subplots(figsize=(10, 4.5))
        bar_cols = ["#3273C0" if v > 0 else "#d94f3d" for v in theft_corr.values]
        bars = ax2.barh(theft_corr.index, theft_corr.values, color=bar_cols, alpha=0.85)
        ax2.axvline(0, color="#9ca3af", linewidth=1)
        ax2.bar_label(bars, fmt="%.3f", padding=4, color="#6b7280", fontsize=8)
        ax2.set_xlabel("Correlation Coefficient")
        apply_style(fig2, [ax2])
        ax2.set_title("Correlation with theft_found (Blue = positive, Red = negative)")
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 4 — Theft Profiles
# ══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-label">Theft Consumer Profile Analysis</p>', unsafe_allow_html=True)

    theft_df    = df_main[df_main["theft_found"] == 1]
    legit_df    = df_main[df_main["theft_found"] == 0]
    gt_theft_df = df[df["true_theft_found"] == 1]

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Recorded Theft Cases", f"{len(theft_df):,}")
    t2.metric("Ground Truth Theft",   f"{len(gt_theft_df):,}")
    t3.metric("Label Flip Rate",      f"{df['label_flipped'].mean()*100:.1f}%")
    t4.metric("Avg Revenue Loss",     f"Rs. {theft_df['estimated_revenue_loss'].mean():,.0f}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Feature Mean Comparison: Theft vs Legitimate</p>', unsafe_allow_html=True)

    comp_df = pd.DataFrame({
        "Feature":              FEATURE_COLS,
        "Theft Avg":            [theft_df[c].mean() for c in FEATURE_COLS],
        "Legitimate Avg":       [legit_df[c].mean() for c in FEATURE_COLS],
    })
    comp_df["Ratio (Theft / Legit)"] = (
        comp_df["Theft Avg"] / comp_df["Legitimate Avg"].replace(0, np.nan)
    ).round(2)
    st.dataframe(
        comp_df.style.format({
            "Theft Avg": "{:.3f}",
            "Legitimate Avg": "{:.3f}",
            "Ratio (Theft / Legit)": "{:.2f}x",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Tamper Event Counts: Theft vs Legitimate</p>', unsafe_allow_html=True)

    tamper_feats = [
        "magnetic_interference_events", "reverse_current_events",
        "meter_cover_open_events",      "neutral_disturbance_events",
        "voltage_anomaly_events",        "communication_failure_events",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    axes = axes.flatten()
    for i, feat in enumerate(tamper_feats):
        ax = axes[i]
        t_vals = theft_df[feat].value_counts().sort_index()
        l_vals = legit_df[feat].value_counts().sort_index()
        all_idx = sorted(set(t_vals.index) | set(l_vals.index))
        w = 0.4
        x = np.arange(len(all_idx))
        ax.bar(x - w / 2, [t_vals.get(v, 0) for v in all_idx], w, color="#3273C0", alpha=0.85, label="Theft")
        ax.bar(x + w / 2, [l_vals.get(v, 0) for v in all_idx], w, color="#b0c8e8", alpha=0.85, label="Legitimate")
        ax.set_xticks(x)
        ax.set_xticklabels(all_idx, fontsize=8)
        ax.set_title(feat.replace("_", " ").title(), fontsize=9, fontweight="bold", color="#111827")
        for sp in ax.spines.values():
            sp.set_edgecolor("#e2e6ea")
        ax.set_facecolor("#ffffff")
        ax.tick_params(colors="#374151", labelsize=8)
        if i == 0:
            ax.legend(fontsize=8, frameon=True)

    fig.patch.set_facecolor("#ffffff")
    fig.suptitle("Tamper Event Distribution: Theft vs Legitimate",
                 fontsize=13, fontweight="bold", color="#111827")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Theft Type Breakdown</p>', unsafe_allow_html=True)

    tt = df_main[df_main["theft_found"] == 1]["theft_type"].value_counts()
    fig3, ax3 = plt.subplots(figsize=(9, 4.5))
    blues = ["#1a4a8a", "#3273C0", "#4d8fd6", "#7ab0e3", "#a8ccee", "#cfe0f5", "#e8f1fa"]
    wedges, texts, auts = ax3.pie(
        tt.values, labels=tt.index, autopct="%1.1f%%",
        colors=blues[:len(tt)], startangle=140,
        textprops={"fontsize": 9, "color": "#111827"},
        wedgeprops={"edgecolor": "#ffffff", "linewidth": 2},
    )
    for at in auts:
        at.set_fontsize(8)
        at.set_color("#111827")
    ax3.set_title("Theft Type Distribution", fontweight="bold", color="#111827", pad=15)
    fig3.patch.set_facecolor("#ffffff")
    plt.tight_layout()
    st.pyplot(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════
# TAB 5 — Label Analysis
# ══════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<p class="section-label">Recorded vs Ground Truth Labels</p>', unsafe_allow_html=True)

    l1, l2, l3 = st.columns(3)
    l1.metric("Recorded Theft Rate",     f"{df['theft_found'].mean()*100:.2f}%")
    l2.metric("Ground Truth Theft Rate", f"{df['true_theft_found'].mean()*100:.2f}%")
    l3.metric("Label Flipped (noise)",   f"{df['label_flipped'].mean()*100:.2f}%")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Label Agreement Matrix</p>', unsafe_allow_html=True)

    from sklearn.metrics import confusion_matrix as sk_cm
    cm = sk_cm(df["true_theft_found"], df["theft_found"])

    fig4, ax4 = plt.subplots(figsize=(7, 5))
    cmap_blue = sns.light_palette("#3273C0", as_cmap=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap_blue,
        xticklabels=["Recorded: Legitimate", "Recorded: Theft"],
        yticklabels=["True: Legitimate", "True: Theft"],
        ax=ax4, linewidths=2, linecolor="#f5f6f8",
        cbar_kws={"shrink": 0.7},
        annot_kws={"size": 15, "fontweight": "bold", "color": "#111827"},
    )
    ax4.set_xlabel("Recorded (Noisy) Label", color="#6b7280", fontsize=10)
    ax4.set_ylabel("Audit Ground Truth",     color="#6b7280", fontsize=10)
    ax4.tick_params(colors="#374151", labelsize=9)
    ax4.set_title("Label Agreement Matrix (Recorded vs Ground Truth)",
                  fontweight="bold", color="#111827", pad=12)
    fig4.patch.set_facecolor("#ffffff")
    plt.tight_layout()
    st.pyplot(fig4, use_container_width=True)

    st.info(
        "Many consumers recorded as theft are actually legitimate (noisy positive labels). "
        "The model is trained on noisy labels but evaluated against ground truth, "
        "reflecting real-world deployment conditions."
    )

    if "is_vacation_profile" in df_audit.columns:
        vac_count = df_audit["is_vacation_profile"].sum()
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Vacation Profile Consumers</p>', unsafe_allow_html=True)
        st.warning(
            f"**{vac_count:,} consumers are flagged as having vacation profiles.** "
            "These profiles often produce misleading low-consumption signals that inflate false positives."
        )

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0">
        <div style="font-size:1.05rem; font-weight:700; color:#ffffff">TPDDL NTL Portal</div>
        <div style="font-size:0.78rem; color:#6b7280; margin-top:3px">Data Explorer</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("**Dataset**")
    st.markdown("""
    - 10,000 consumer records
    - 54 raw columns
    - 12 model features
    - 8.3% theft rate (recorded)
    - 3.6% theft rate (ground truth)
    """)
