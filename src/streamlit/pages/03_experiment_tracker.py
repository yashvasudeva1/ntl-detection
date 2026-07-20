"""
03_experiment_tracker.py - TPDDL NTL Detection Portal · Experiment Tracker

Browse all MLflow runs from the NTL_Detection_Benchmarking experiment:
  • Leaderboard bar chart ranked by test PR-AUC
  • Train vs Test grouped bar charts for every metric
  • Overfitting scatter plot (train vs test per model)
  • Run detail panel with full metric breakdown and parameters
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from _theme import (  # noqa: E402
    BENCHMARK_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    inject_css,
    load_threshold,
    page_header,
    sidebar_branding,
)

st.set_page_config(
    page_title="Experiment Tracker · TPDDL NTL",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

_BLUE  = "#3273C0"
_RED   = "#EF4444"
_GREEN = "#10B981"
_AMBER = "#F59E0B"

_PLOTLY_BASE = dict(
    font_family="Inter, sans-serif",
    font_color="#111827",
    paper_bgcolor="white",
    plot_bgcolor="#f5f6f8",
    margin=dict(l=10, r=10, t=50, b=10),
)

_AXIS_STYLE   = dict(color="#111827", tickfont=dict(color="#111827", family="Inter, sans-serif"))
_LEGEND_STYLE = dict(font=dict(color="#111827", family="Inter, sans-serif"))

_METRIC_COLS = {
    "PR-AUC":    ("metrics.train_pr_auc",    "metrics.test_pr_auc"),
    "Precision": ("metrics.train_precision", "metrics.test_precision"),
    "Recall":    ("metrics.train_recall",    "metrics.test_recall"),
    "F1-Score":  ("metrics.train_f1",        "metrics.test_f1"),
}


def _apply_text_styles(fig: go.Figure) -> go.Figure:
    """Apply consistent black-text styling to every axis, legend, and title."""
    fig.update_layout(
        **_PLOTLY_BASE,
        xaxis=_AXIS_STYLE,
        yaxis=_AXIS_STYLE,
        legend=_LEGEND_STYLE,
        title_font=dict(color="#111827", family="Inter, sans-serif"),
        coloraxis_colorbar=dict(
            tickfont=dict(color="#111827"),
            title_font=dict(color="#111827"),
        ),
    )
    fig.update_xaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    fig.update_yaxes(tickfont=dict(color="#111827"), title_font=dict(color="#111827"))
    return fig


def _setup_mlflow() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_experiments() -> dict[str, str]:
    """Return {experiment_name: experiment_id} for all MLflow experiments."""
    try:
        _setup_mlflow()
        return {exp.name: exp.experiment_id for exp in mlflow.search_experiments()}
    except Exception as exc:
        st.error(f"Cannot connect to MLflow: {exc}")
        return {}


@st.cache_data(ttl=60, show_spinner=False)
def fetch_runs(experiment_id: str) -> pd.DataFrame:
    """Fetch all runs for the given experiment, sorted by test_pr_auc descending."""
    try:
        _setup_mlflow()
        return mlflow.search_runs(
            experiment_ids=[experiment_id],
            order_by=["metrics.test_pr_auc DESC"],
        )
    except Exception:
        return pd.DataFrame()


def _fmt_duration(row: pd.Series) -> str:
    try:
        delta = row["end_time"] - row["start_time"]
        secs  = int(delta.total_seconds())
        return f"{secs // 60}m {secs % 60}s"
    except Exception:
        return "-"


def _safe(val, fmt: str = ".4f") -> str:
    try:
        return format(float(val), fmt)
    except Exception:
        return "-"


def _model_name(row: pd.Series) -> str:
    return row.get("tags.mlflow.runName") or row.get("run_id", "")[:8]


def _build_long_df(runs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot the MLflow runs DataFrame into long format for charting.

    Returns a DataFrame with columns: Model, Metric, Split, Value.
    Only rows where both train and test columns are present are included.
    """
    records = []
    for _, row in runs_df.iterrows():
        name = _model_name(row)
        for metric_label, (train_col, test_col) in _METRIC_COLS.items():
            train_val = row.get(train_col)
            test_val  = row.get(test_col)
            if pd.notna(train_val):
                records.append({"Model": name, "Metric": metric_label, "Split": "Train", "Value": float(train_val)})
            if pd.notna(test_val):
                records.append({"Model": name, "Metric": metric_label, "Split": "Test",  "Value": float(test_val)})
    return pd.DataFrame(records)


def chart_leaderboard(runs_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart ranking all runs by test PR-AUC."""
    cols_needed = {"tags.mlflow.runName", "metrics.test_pr_auc", "run_id"}
    if not cols_needed.issubset(runs_df.columns):
        return go.Figure()

    df = runs_df[list(cols_needed)].dropna(subset=["metrics.test_pr_auc"]).copy()
    df["name"] = df["tags.mlflow.runName"].fillna(df["run_id"].str[:8])
    df = df.sort_values("metrics.test_pr_auc", ascending=True)

    fig = go.Figure(go.Bar(
        x=df["metrics.test_pr_auc"],
        y=df["name"],
        orientation="h",
        marker_color=_BLUE,
        marker_line_width=0,
        text=df["metrics.test_pr_auc"].apply(lambda v: f"{v:.4f}"),
        textposition="outside",
        textfont=dict(color="#111827"),
    ))
    fig.add_vline(
        x=0.65,
        line_dash="dash",
        line_color="#9ca3af",
        annotation_text="65% precision target",
        annotation_font_color="#111827",
    )
    fig.update_layout(
        title="Model Leaderboard - Test PR-AUC",
        xaxis_title="Test PR-AUC",
        xaxis_range=[0, 1.1],
    )
    return _apply_text_styles(fig)


def chart_train_vs_test_grouped(long_df: pd.DataFrame, metric: str) -> go.Figure:
    """
    Grouped horizontal bar chart comparing train and test scores for one metric.

    Models are ordered by their test score ascending so the best performer
    appears at the top.
    """
    df = long_df[long_df["Metric"] == metric].copy()
    if df.empty:
        return go.Figure()

    model_order = (
        df[df["Split"] == "Test"]
        .sort_values("Value", ascending=True)["Model"]
        .tolist()
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Train",
        x=df[df["Split"] == "Train"].set_index("Model").reindex(model_order)["Value"],
        y=model_order,
        orientation="h",
        marker_color=_BLUE,
        marker_line_width=0,
        opacity=0.65,
        text=df[df["Split"] == "Train"].set_index("Model").reindex(model_order)["Value"].apply(
            lambda v: f"{v:.3f}" if pd.notna(v) else ""
        ),
        textposition="inside",
        textfont=dict(color="#ffffff", size=10),
    ))
    fig.add_trace(go.Bar(
        name="Test",
        x=df[df["Split"] == "Test"].set_index("Model").reindex(model_order)["Value"],
        y=model_order,
        orientation="h",
        marker_color=_AMBER,
        marker_line_width=0,
        text=df[df["Split"] == "Test"].set_index("Model").reindex(model_order)["Value"].apply(
            lambda v: f"{v:.3f}" if pd.notna(v) else ""
        ),
        textposition="outside",
        textfont=dict(color="#111827", size=10),
    ))
    fig.update_layout(
        barmode="group",
        title=f"Train vs Test - {metric}",
        xaxis_title=metric,
        xaxis_range=[0, 1.15],
        legend=dict(
            orientation="h", y=1.08, x=0,
            font=dict(color="#111827"),
        ),
    )
    return _apply_text_styles(fig)


def chart_overfitting_scatter(long_df: pd.DataFrame, metric: str) -> go.Figure:
    """
    Scatter plot of train score (x) vs test score (y) per model.

    Points on the diagonal line have zero overfitting; points below it are
    overfitting (train > test). Each model is labelled directly on the chart.
    """
    train_df = long_df[(long_df["Metric"] == metric) & (long_df["Split"] == "Train")].set_index("Model")["Value"]
    test_df  = long_df[(long_df["Metric"] == metric) & (long_df["Split"] == "Test")].set_index("Model")["Value"]
    common   = train_df.index.intersection(test_df.index)

    if common.empty:
        return go.Figure()

    models      = list(common)
    train_vals  = train_df.loc[models].values
    test_vals   = test_df.loc[models].values
    gap_vals    = train_vals - test_vals

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="No overfitting (diagonal)",
        line=dict(color="#9ca3af", dash="dash", width=1),
        showlegend=True,
    ))

    fig.add_trace(go.Scatter(
        x=train_vals,
        y=test_vals,
        mode="markers+text",
        text=models,
        textposition="top center",
        textfont=dict(color="#111827", size=9),
        marker=dict(
            color=gap_vals,
            colorscale=[[0, _GREEN], [0.5, _AMBER], [1, _RED]],
            size=12,
            colorbar=dict(
                title="Train − Test Gap",
                title_font=dict(color="#111827"),
                tickfont=dict(color="#111827"),
            ),
            showscale=True,
        ),
        name="Model",
        hovertemplate=(
            "<b>%{text}</b><br>"
            f"Train {metric}: %{{x:.4f}}<br>"
            f"Test  {metric}: %{{y:.4f}}<br>"
            "Gap: %{marker.color:.4f}<extra></extra>"
        ),
    ))

    fig.update_layout(
        title=f"Overfitting Diagnostic - {metric}",
        xaxis_title=f"Train {metric}",
        yaxis_title=f"Test {metric}",
        xaxis_range=[0, 1.05],
        yaxis_range=[0, 1.05],
        legend=dict(orientation="h", y=1.08, font=dict(color="#111827")),
    )
    return _apply_text_styles(fig)


def chart_gap_bar(long_df: pd.DataFrame, metric: str) -> go.Figure:
    """
    Bar chart of the Train − Test gap per model, sorted by gap descending.

    Highlights which models overfit the most on the selected metric.
    """
    train_df = long_df[(long_df["Metric"] == metric) & (long_df["Split"] == "Train")].set_index("Model")["Value"]
    test_df  = long_df[(long_df["Metric"] == metric) & (long_df["Split"] == "Test")].set_index("Model")["Value"]
    common   = train_df.index.intersection(test_df.index)

    if common.empty:
        return go.Figure()

    gap = (train_df.loc[common] - test_df.loc[common]).sort_values(ascending=True)
    colours = [_RED if v > 0.1 else (_AMBER if v > 0.03 else _GREEN) for v in gap.values]

    fig = go.Figure(go.Bar(
        x=gap.values,
        y=gap.index.tolist(),
        orientation="h",
        marker_color=colours,
        marker_line_width=0,
        text=[f"{v:+.3f}" for v in gap.values],
        textposition="outside",
        textfont=dict(color="#111827", size=10),
    ))
    fig.update_layout(
        title=f"Generalisation Gap - {metric} (Train − Test)",
        xaxis_title="Gap",
        xaxis_range=[min(gap.min() - 0.05, -0.05), max(gap.max() + 0.1, 0.15)],
    )
    return _apply_text_styles(fig)


page_header(
    title="Experiment Tracker",
    subtitle="Tata Power Delhi Distribution Ltd. &nbsp;&mdash;&nbsp; MLflow Benchmarking Dashboard",
)

threshold = load_threshold()
sidebar_branding(threshold=threshold)

experiments = fetch_experiments()

if not experiments:
    st.warning("No experiments found. Please run `src/experimentation.py` first.")
    st.stop()

with st.sidebar:
    selected_exp = st.selectbox(
        "Experiment",
        options=list(experiments.keys()),
        index=list(experiments.keys()).index(BENCHMARK_EXPERIMENT)
              if BENCHMARK_EXPERIMENT in experiments else 0,
        key="exp_selector",
    )

experiment_id = experiments[selected_exp]
runs_df = fetch_runs(experiment_id)

if runs_df.empty:
    st.info(f"No runs found for **{selected_exp}**. Run training first.")
    st.stop()

def _run_label(run_id: str) -> str:
    row    = runs_df[runs_df["run_id"] == run_id].iloc[0]
    name   = row.get("tags.mlflow.runName", "-") or "-"
    pr_auc = _safe(row.get("metrics.test_pr_auc", None))
    return f"{name} · PR-AUC {pr_auc}"

latest_run_id = (
    runs_df.sort_values("start_time", ascending=False).iloc[0]["run_id"]
    if "start_time" in runs_df.columns else runs_df.iloc[0]["run_id"]
)

with st.sidebar:
    st.markdown("**Select Run**")
    run_options   = runs_df["run_id"].tolist()
    default_index = run_options.index(latest_run_id) if latest_run_id in run_options else 0
    selected_run_id = st.selectbox(
        "Run",
        options=run_options,
        format_func=_run_label,
        index=default_index,
        key="run_selector",
    )

long_df = _build_long_df(runs_df)

st.markdown('<p class="section-label">Leaderboard - All Runs</p>', unsafe_allow_html=True)
st.plotly_chart(chart_leaderboard(runs_df), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

st.markdown('<p class="section-label">Train vs Test - Metric Comparison</p>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="context-block" style="margin-bottom:1.2rem;">
        Each tab shows every model's <strong>train score</strong> (blue) alongside its
        <strong>test score</strong> (amber) for the selected metric. A large gap between
        the two bars indicates overfitting.
    </div>
    """,
    unsafe_allow_html=True,
)

tab_prauc, tab_prec, tab_rec, tab_f1 = st.tabs(["PR-AUC", "Precision", "Recall", "F1-Score"])

with tab_prauc:
    st.plotly_chart(chart_train_vs_test_grouped(long_df, "PR-AUC"), use_container_width=True)
with tab_prec:
    st.plotly_chart(chart_train_vs_test_grouped(long_df, "Precision"), use_container_width=True)
with tab_rec:
    st.plotly_chart(chart_train_vs_test_grouped(long_df, "Recall"), use_container_width=True)
with tab_f1:
    st.plotly_chart(chart_train_vs_test_grouped(long_df, "F1-Score"), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

st.markdown('<p class="section-label">Overfitting Diagnostics</p>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="context-block" style="margin-bottom:1.2rem;">
        <strong>Left:</strong> Scatter plot - models lying on the dashed diagonal generalise perfectly;
        models below the line overfit (train &gt; test).
        Colour intensity shows the magnitude of the gap.<br>
        <strong>Right:</strong> Gap bar - models sorted by Train − Test score.
        Red bars signal significant overfitting; green bars indicate stable generalisation.
    </div>
    """,
    unsafe_allow_html=True,
)

diag_metric = st.selectbox(
    "Select metric for overfitting analysis",
    options=list(_METRIC_COLS.keys()),
    key="diag_metric_selector",
)

col_scatter, col_gap = st.columns(2)
with col_scatter:
    st.plotly_chart(chart_overfitting_scatter(long_df, diag_metric), use_container_width=True)
with col_gap:
    st.plotly_chart(chart_gap_bar(long_df, diag_metric), use_container_width=True)

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

st.markdown('<p class="section-label">Full Train vs Test Table - All Models</p>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="context-block" style="margin-bottom:1.2rem;">
        Side-by-side train and test scores for every metric across all models.
        Use this table to identify which models transfer well to unseen data.
    </div>
    """,
    unsafe_allow_html=True,
)

if not long_df.empty:
    pivot = long_df.pivot_table(index="Model", columns=["Metric", "Split"], values="Value")
    pivot.columns = [f"{m} ({s})" for m, s in pivot.columns]
    col_order = []
    for metric in _METRIC_COLS:
        for split in ["Train", "Test"]:
            col = f"{metric} ({split})"
            if col in pivot.columns:
                col_order.append(col)
    pivot = pivot[col_order].round(4)

    def _colour_gap(val: float) -> str:
        if pd.isna(val):
            return ""
        if val >= 0.7:
            return "background-color: #d1fae5; color: #065f46"
        if val >= 0.5:
            return "background-color: #fef3c7; color: #92400e"
        return "background-color: #fee2e2; color: #991b1b"

    test_cols = [c for c in pivot.columns if "(Test)" in c]
    styled = pivot.style.applymap(_colour_gap, subset=test_cols).format("{:.4f}", na_rep="-")
    st.dataframe(styled, use_container_width=True)
else:
    st.info("No train/test metric data found. Ensure the experimentation script logged both train and test metrics.")

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

sel_row  = runs_df[runs_df["run_id"] == selected_run_id].iloc[0]
is_latest = selected_run_id == latest_run_id

if is_latest:
    st.success("Viewing the most recent run")

run_name = sel_row.get("tags.mlflow.runName") or selected_run_id[:8]
st.markdown(f'<p class="section-label">Run Details - {run_name}</p>', unsafe_allow_html=True)

metrics_raw = {
    k.replace("metrics.", ""): v
    for k, v in sel_row.items()
    if k.startswith("metrics.") and pd.notna(v)
}
params_raw = {
    k.replace("params.", ""): v
    for k, v in sel_row.items()
    if k.startswith("params.") and pd.notna(v)
}

ordered_kpis = [
    ("train_pr_auc", "Train PR-AUC"),
    ("test_pr_auc",  "Test PR-AUC"),
    ("train_precision", "Train Precision"),
    ("test_precision",  "Test Precision"),
    ("train_recall",    "Train Recall"),
    ("test_recall",     "Test Recall"),
    ("train_f1",        "Train F1"),
    ("test_f1",         "Test F1"),
    ("optimal_threshold", "Optimal Threshold"),
]
visible = [(label, metrics_raw[key]) for key, label in ordered_kpis if key in metrics_raw]

if visible:
    per_row = 5
    for chunk_start in range(0, len(visible), per_row):
        chunk = visible[chunk_start : chunk_start + per_row]
        cols  = st.columns(len(chunk))
        for col, (label, val) in zip(cols, chunk):
            col.markdown(
                f"""<div class="info-card">
                    <div class="info-card-label">{label}</div>
                    <div class="info-card-value">{float(val):.4f}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col_m, col_p = st.columns(2)

with col_m:
    st.markdown('<p class="section-label">All Metrics</p>', unsafe_allow_html=True)
    shown_keys = {key for key, _ in ordered_kpis}
    remaining  = {k: v for k, v in metrics_raw.items() if k not in shown_keys}
    if remaining:
        rows = [{"Metric": k.replace("_", " ").title(), "Value": round(float(v), 6)} for k, v in remaining.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No additional metrics.")

with col_p:
    st.markdown('<p class="section-label">Parameters</p>', unsafe_allow_html=True)
    if params_raw:
        rows_p = [{"Parameter": k, "Value": v} for k, v in params_raw.items()]
        st.dataframe(pd.DataFrame(rows_p), use_container_width=True, hide_index=True)
    else:
        st.info("No parameters logged.")

st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
st.markdown('<p class="section-label">Run Metadata</p>', unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
m1.metric("Status",   sel_row.get("status", "-"))
m2.metric("Run ID",   selected_run_id[:12] + "…")
m3.metric("Duration", _fmt_duration(sel_row))

artifact_uri = sel_row.get("artifact_uri", "-")
st.markdown('<p class="section-label">Artifact URI</p>', unsafe_allow_html=True)
st.code(artifact_uri, language="bash")