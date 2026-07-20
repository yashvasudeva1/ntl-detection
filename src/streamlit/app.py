from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="TPDDL NTL Detection Portal",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTIC_IMAGE = PROJECT_ROOT / "reports" / "figures" / "comprehensive_train_vs_test_diagnostics.png"

# ── Shared CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    font-size: 14px;
}

.stApp {
    background-color: #f5f6f8;
}

/* Hide default streamlit chrome */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }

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

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1a1a2e;
    border-right: 1px solid #e2e6ea;
}
section[data-testid="stSidebar"] * {
    color: #c9d1d9 !important;
}
[data-testid="stSidebarNav"] span {
    text-transform: capitalize !important;
}
section[data-testid="stSidebar"] .stMarkdown code {
    background: #2a2a3e;
    color: #3273C0 !important;
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 0.78rem;
}

/* Page header bar */
.page-header {
    background-color: #ffffff;
    border-bottom: 3px solid #3273C0;
    padding: 1.4rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.page-header-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #111827;
    margin: 0;
    letter-spacing: -0.3px;
}
.page-header-sub {
    font-size: 0.88rem;
    color: #6b7280;
    margin: 4px 0 0 0;
}

/* Section label */
.section-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #3273C0;
    margin-bottom: 0.6rem;
}

/* Info cards */
.info-card {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-top: 3px solid #3273C0;
    border-radius: 4px;
    padding: 1.2rem 1.4rem;
}
.info-card-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #9ca3af;
    margin-bottom: 0.3rem;
}
.info-card-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #111827;
    line-height: 1.1;
}
.info-card-sub {
    font-size: 0.78rem;
    color: #6b7280;
    margin-top: 0.2rem;
}

/* Tag pills */
.tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 3px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px 3px 2px 0;
}
.tag-blue   { background: #dbeafe; color: #1d4ed8; }
.tag-grey   { background: #f3f4f6; color: #374151; }
.tag-green  { background: #d1fae5; color: #065f46; }
.tag-orange { background: #fff7ed; color: #c2410c; }

/* Divider */
.section-divider {
    border: none;
    border-top: 1px solid #e2e6ea;
    margin: 1.5rem 0;
}

/* Context block */
.context-block {
    background: #ffffff;
    border: 1px solid #e2e6ea;
    border-left: 4px solid #3273C0;
    border-radius: 4px;
    padding: 1.1rem 1.4rem;
    font-size: 0.88rem;
    color: #374151;
    line-height: 1.7;
}

/* Navigation table */
.nav-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}
.nav-table th {
    background: #3273C0;
    color: #ffffff;
    padding: 8px 14px;
    text-align: left;
    font-weight: 600;
}
.nav-table td {
    padding: 8px 14px;
    border-bottom: 1px solid #e2e6ea;
    color: #374151;
    background: #ffffff;
}
.nav-table tr:last-child td { border-bottom: none; }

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
[data-testid="stMetricDelta"] svg {
    fill: #6b7280 !important;
}

/* ── Widget labels (slider, radio, selectbox, checkbox, input) ── */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
.stSlider label, .stSlider > label,
.stRadio label, .stRadio > label,
.stSelectbox label, .stSelectbox > label,
.stMultiSelect label, .stMultiSelect > label,
.stCheckbox label, .stCheckbox > label,
.stNumberInput label, .stNumberInput > label,
.stTextInput label, .stTextInput > label,
.stTextArea label, .stTextArea > label,
.stFileUploader label, .stFileUploader > label {
    color: #374151 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
/* Radio button option text */
.stRadio div[role="radiogroup"] label,
.stRadio div[role="radiogroup"] p {
    color: #374151 !important;
}
/* Slider tick / current value text */
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] {
    color: #9ca3af !important;
}
/* Selectbox / dropdown placeholder & selected text */
.stSelectbox div[data-baseweb="select"] span,
.stMultiSelect div[data-baseweb="select"] span {
    color: #111827 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Page Header ───────────────────────────────────────────────────────────────
header_left, header_right = st.columns([6, 1])

with header_left:
    st.markdown("""
    <div class="page-header" style="margin-bottom: 0;">
        <div style="flex: 1;">
            <p class="page-header-title">TPDDL Non-Technical Loss Detection Portal</p>
            <p class="page-header-sub">
                Tata Power Delhi Distribution Ltd. &nbsp;&mdash;&nbsp;
                AI-assisted electricity theft detection &nbsp;&mdash;&nbsp;
                Logistic Regression &nbsp;&middot;&nbsp; MLflow Run
                <code style="background:#f3f4f6; color:#3273C0; padding:1px 6px; border-radius:3px;
                             font-size:0.82rem">8f1ef9e5611c422da46791179ef5539f</code>
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_right:
    st.image(PROJECT_ROOT / "src" / "streamlit" / "Tata_Power-DDL_Logo_JPEG.jpg", width="stretch")

st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)


# ── KPI Row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-label">Test Precision</div>
        <div class="info-card-value">73.4%</div>
        <div class="info-card-sub">Target: 65% &mdash; exceeded</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-label">Test Recall</div>
        <div class="info-card-value">97.2%</div>
        <div class="info-card-sub">Near-complete theft coverage</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-label">Test PR-AUC</div>
        <div class="info-card-value">0.9696</div>
        <div class="info-card-sub">Evaluated on audit ground truth</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-label">Optimal Threshold</div>
        <div class="info-card-value">0.6725</div>
        <div class="info-card-sub">Calibrated to 65% precision floor</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── About ─────────────────────────────────────────────────────────────────────
left, right = st.columns([3, 2])

with left:
    st.markdown('<p class="section-label">About This Portal</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="context-block">
        This portal provides end-to-end intelligence for the NTL detection pipeline.
        Navigate through the pages using the sidebar to access data exploration,
        model diagnostics, MLflow experiment comparison, and live inference.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">Navigation</p>', unsafe_allow_html=True)
    st.markdown("""
    <table class="nav-table">
        <thead><tr><th>Page</th><th>Purpose</th></tr></thead>
        <tbody>
            <tr><td><strong>Home</strong></td><td>Project overview and model summary</td></tr>
            <tr><td><strong>Data Explorer</strong></td><td>EDA — distributions, correlations, theft patterns</td></tr>
            <tr><td><strong>Model Intelligence</strong></td><td>Coefficients, PR/ROC curves, threshold analysis</td></tr>
            <tr><td><strong>Experiment Tracker</strong></td><td>All 15 models logged in MLflow, compared</td></tr>
            <tr><td><strong>Live Inference</strong></td><td>Upload meter data — get a ranked enforcement hit-list</td></tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

with right:
    st.markdown('<p class="section-label">Model Card</p>', unsafe_allow_html=True)
    st.markdown("""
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
        </table>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

# ── Business Context ──────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Business Context</p>', unsafe_allow_html=True)

b1, b2, b3 = st.columns(3)

with b1:
    st.markdown("""
    <div class="context-block" style="border-left-color:#111827">
        <strong>Problem</strong><br><br>
        Non-Technical Losses (NTL) — electricity theft, meter tampering, and billing fraud —
        cost Indian DISCOMs billions annually. TPDDL needs high-precision detection to
        direct limited field crews efficiently.
    </div>
    """, unsafe_allow_html=True)

with b2:
    st.markdown("""
    <div class="context-block" style="border-left-color:#3273C0">
        <strong>KPI: Precision</strong><br><br>
        A dry truck roll (sending field crew to an innocent consumer) wastes Rs.1,500&ndash;5,000
        per visit. The model is threshold-calibrated to achieve at least 65% precision
        as a hard operational constraint.
    </div>
    """, unsafe_allow_html=True)

with b3:
    st.markdown("""
    <div class="context-block" style="border-left-color:#6b7280">
        <strong>Label Noise Strategy</strong><br><br>
        Training uses recorded (noisy) labels since ground-truth audits are expensive.
        Model quality is measured against the audit trail ground truth &mdash; a realistic
        production evaluation setup.
    </div>
    """, unsafe_allow_html=True )

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 1rem 0 0.5rem 0;">
        <div style="font-size:1.1rem; font-weight:700; color:#ffffff; letter-spacing:-0.2px">
            TPDDL NTL Portal
        </div>
        <div style="font-size:0.78rem; color:#6b7280; margin-top:3px">
            Non-Technical Loss Detection
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("**Quick Reference**")
    st.markdown("""
    - Dataset: 10,000 consumers
    - Features: 12 meter signals
    - Theft (recorded): 8.3%
    - Theft (ground truth): 3.6%
    - Optimal Threshold: 0.6725
    """)

    st.divider()

    st.markdown("**MLflow Run ID**")
    st.code("8f1ef9e5611c422da46791179ef5539f", language=None)
    st.markdown("**Experiment**")
    st.code("NTL_Detection_Benchmarking", language=None)