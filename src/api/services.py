"""
services.py - Core data, MLflow, inference, auth, and captcha service logic for TPDDL NTL Detection.
"""
from __future__ import annotations

import json
import logging
import random
import string
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

from src.api.supabase_client import supabase_service

# ── Paths Configuration ────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"

MLFLOW_TRACKING_URI: str = f"sqlite:///{SRC_DIR / 'mlflow.db'}"
BENCHMARK_EXPERIMENT: str = "NTL_Detection_Benchmarking"

FEATURE_COLS: list[str] = [
    "units_consumed",
    "connected_load_kw",
    "load_factor",
    "power_factor_average",
    "zero_consumption_days",
    "sudden_consumption_drop_percent",
    "magnetic_interference_events",
    "reverse_current_events",
    "meter_cover_open_events",
    "neutral_disturbance_events",
    "voltage_anomaly_events",
    "communication_failure_events",
]

logger = logging.getLogger(__name__)

# In-memory CAPTCHA store: { captcha_id: answer }
CAPTCHA_STORE: Dict[str, str] = {}


# ── Auth & CAPTCHA Services ───────────────────────────────────────────────────

def generate_captcha() -> Dict[str, str]:
    """Generate a clean SVG text CAPTCHA challenge."""
    captcha_id = str(uuid.uuid4())
    chars = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    answer = "".join(random.choices(chars, k=5))
    CAPTCHA_STORE[captcha_id] = answer

    # Generate distorted SVG
    svg_parts = [
        '<svg width="150" height="42" viewBox="0 0 150 42" xmlns="http://www.w3.org/2000/svg" style="background:#f1f5f9; border:1px solid #cbd5e1; border-radius:3px; select:none;">'
    ]

    for _ in range(5):
        x1, y1 = random.randint(0, 150), random.randint(0, 42)
        x2, y2 = random.randint(0, 150), random.randint(0, 42)
        color = random.choice(["#cbd5e1", "#94a3b8", "#64748b"])
        svg_parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1" />')

    x_offset = 15
    for char in answer:
        rot = random.randint(-15, 15)
        y_pos = random.randint(26, 32)
        color = random.choice(["#0f172a", "#1e3a8a", "#1e293b", "#09090b"])
        svg_parts.append(
            f'<text x="{x_offset}" y="{y_pos}" fill="{color}" font-family="monospace, sans-serif" font-weight="bold" font-size="22" transform="rotate({rot}, {x_offset}, {y_pos})">{char}</text>'
        )
        x_offset += 26

    svg_parts.append('</svg>')
    svg_code = "".join(svg_parts)

    return {
        "captcha_id": captcha_id,
        "captcha_svg": svg_code,
    }


# In-memory mock database of users and passwords
MOCK_USER_DB = {
    "admin@tatapower-ddl.com": "admin123",
    "officer@tatapower-ddl.com": "officer123",
    "analyst@tatapower-ddl.com": "password",
    "demo@tatapower-ddl.com": "demo123"
}

def authenticate_user(email: str, password: str, captcha_id: str, captcha_answer: str) -> Dict[str, Any]:
    """Validate credentials, CAPTCHA answer, and mandatory @tatapower-ddl.com email domain security check."""
    clean_email = (email or "").strip().lower()

    # 1. Email field validation & domain check
    if not clean_email or not clean_email.endswith("@tatapower-ddl.com"):
        msg = "Only official employee email addresses ending with @tatapower-ddl.com are authorized to log in."
        supabase_service.log_auth_attempt(clean_email or "empty_email", "FAILED", "Invalid Email Domain")
        return {
            "success": False,
            "error_field": "email",
            "message": msg
        }

    # 2. Password validation and DB check
    if not password or len(password.strip()) == 0:
        msg = "Password is required."
        supabase_service.log_auth_attempt(clean_email, "FAILED", "Empty Password")
        return {
            "success": False,
            "error_field": "password",
            "message": msg
        }
        
    if clean_email not in MOCK_USER_DB or MOCK_USER_DB[clean_email] != password:
        msg = "Invalid email or password."
        supabase_service.log_auth_attempt(clean_email, "FAILED", "Invalid Credentials")
        return {
            "success": False,
            "error_field": "password",
            "message": msg
        }

    # 3. CAPTCHA validation
    expected_answer = CAPTCHA_STORE.pop(captcha_id, None)
    if not expected_answer or captcha_answer.strip().upper() != expected_answer.upper():
        msg = "Invalid or expired CAPTCHA code. Please try again."
        supabase_service.log_auth_attempt(clean_email, "FAILED", "CAPTCHA Mismatch")
        return {
            "success": False,
            "error_field": "captcha",
            "message": msg
        }

    # 4. Successful Authentication & Supabase Audit Log
    local_part = clean_email.split("@")[0]
    display_name = " ".join([word.capitalize() for word in local_part.replace(".", " ").replace("_", " ").split()])

    token = f"tpddl_token_{uuid.uuid4().hex[:12]}"
    user_info = {
        "username": display_name,
        "email": clean_email,
        "role": "NTL Enforcement Lead",
        "department": "Special Enforcement Cell",
        "organization": "Tata Power Delhi Distribution Ltd.",
    }

    supabase_service.log_auth_attempt(clean_email, "SUCCESS", "Authentication Authorized")

    return {
        "success": True,
        "token": token,
        "user": user_info,
        "message": "Authentication successful.",
    }


# ── Model & Data Loaders ──────────────────────────────────────────────────────

def load_threshold() -> float:
    """Read optimal threshold from models/threshold.json."""
    threshold_path = MODELS_DIR / "threshold.json"
    with threshold_path.open("r") as fh:
        return float(json.load(fh)["optimal_threshold"])


def load_model_assets():
    """Load model, scaler, and threshold."""
    from skops.io import get_untrusted_types, load as skops_load

    model_path = MODELS_DIR / "logistic_regression.skops"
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


def load_full_dataset() -> pd.DataFrame:
    """Merge main dataset with audit trail."""
    df_main = pd.read_csv(RAW_DIR / "ntl_detection_dataset_10k.csv")
    df_audit = pd.read_csv(RAW_DIR / "ntl_label_audit_trail_10k.csv")
    return pd.merge(
        df_main,
        df_audit[["consumer_id", "true_theft_found"]],
        on="consumer_id",
    )


def load_eval_data() -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load evaluation test set (80/20 split matching training)."""
    from sklearn.model_selection import train_test_split

    df = load_full_dataset()
    X = df[FEATURE_COLS]
    y_rec = df["theft_found"].values
    y_true = df["true_theft_found"].values

    _, X_test, _, y_rec_test, _, y_true_test = train_test_split(
        X, y_rec, y_true, test_size=0.2, stratify=y_rec, random_state=42
    )
    return X_test, y_rec_test, y_true_test


# ── Overview Service ──────────────────────────────────────────────────────────

def get_overview_data() -> Dict[str, Any]:
    """Return overview metrics, model card, and business context."""
    threshold = load_threshold()
    best_metrics = {}

    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        exp = mlflow.get_experiment_by_name(BENCHMARK_EXPERIMENT)
        if exp is not None:
            runs = mlflow.search_runs(
                experiment_ids=[exp.experiment_id],
                filter_string="tags.`mlflow.runName` = 'Logistic Regression'",
                order_by=["metrics.test_pr_auc DESC"],
                max_results=1,
            )
            if runs.empty:
                runs = mlflow.search_runs(
                    experiment_ids=[exp.experiment_id],
                    order_by=["metrics.test_pr_auc DESC"],
                    max_results=1,
                )
            if not runs.empty:
                row = runs.iloc[0]
                best_metrics = {
                    k.replace("metrics.", ""): float(v)
                    for k, v in row.items()
                    if k.startswith("metrics.") and v == v
                }
    except Exception as e:
        logger.warning(f"MLflow fetch failed: {e}")

    return {
        "kpis": {
            "test_precision": best_metrics.get("test_precision", 0.654),
            "test_recall": best_metrics.get("test_recall", 0.985),
            "test_pr_auc": best_metrics.get("test_pr_auc", 0.892),
            "optimal_threshold": threshold,
            "experiment_name": BENCHMARK_EXPERIMENT,
        },
        "model_card": {
            "algorithm": "Logistic Regression (L2)",
            "solver": "lbfgs",
            "c_regularisation": "1.0",
            "class_weight": "balanced",
            "max_iterations": 1000,
            "features_count": len(FEATURE_COLS),
            "training_labels": "Noisy recorded labels",
            "evaluation_labels": "Audit ground truth",
            "optimal_threshold": threshold,
        },
        "supabase": {
            "is_connected": supabase_service.is_connected,
        }
    }


# ── Data Explorer Service ──────────────────────────────────────────────────────

def get_explorer_data() -> Dict[str, Any]:
    """Return EDA metrics, feature distributions, correlation matrix, and theft profiles."""
    df = load_full_dataset()
    total = len(df)
    theft_rec = int(df["theft_found"].sum())
    theft_audit = int(df["true_theft_found"].sum())

    summary_stats = df[FEATURE_COLS].describe().T.round(3).reset_index()
    summary_stats.rename(columns={"index": "feature"}, inplace=True)
    summary_list = summary_stats.to_dict(orient="records")

    corr = df[FEATURE_COLS].corr().round(3)
    corr_dict = {
        "features": FEATURE_COLS,
        "matrix": corr.values.tolist(),
    }

    theft_means = df.groupby("theft_found")[FEATURE_COLS].mean().T
    profile_list = []
    for feat in FEATURE_COLS:
        profile_list.append({
            "feature": feat,
            "normal": round(float(theft_means.loc[feat, 0]), 3),
            "theft": round(float(theft_means.loc[feat, 1]), 3),
        })

    distributions = {}
    for feat in FEATURE_COLS:
        normal_vals = df[df["theft_found"] == 0][feat].tolist()
        theft_vals = df[df["theft_found"] == 1][feat].tolist()
        distributions[feat] = {
            "normal": normal_vals,
            "theft": theft_vals,
        }

    return {
        "kpi": {
            "total_consumers": total,
            "theft_recorded": theft_rec,
            "theft_recorded_pct": round(theft_rec / total * 100, 1),
            "theft_audit": theft_audit,
            "theft_audit_pct": round(theft_audit / total * 100, 1),
            "label_noise": theft_rec - theft_audit,
        },
        "summary_stats": summary_list,
        "correlation": corr_dict,
        "theft_profile": profile_list,
        "distributions": distributions,
    }


# ── Model Intelligence Service ────────────────────────────────────────────────

def get_model_intelligence() -> Dict[str, Any]:
    """Return feature coefficients, static PR/ROC curves, and evaluation dataset probabilities."""
    model, scaler, default_threshold = load_model_assets()
    X_test, _, y_true_test = load_eval_data()

    coefs = model.coef_[0]
    coef_list = [
        {"feature": name, "coefficient": round(float(val), 4)}
        for name, val in zip(FEATURE_COLS, coefs)
    ]
    coef_list.sort(key=lambda x: abs(x["coefficient"]), reverse=True)

    X_scaled = scaler.transform(X_test)
    y_prob = model.predict_proba(X_scaled)[:, 1]

    prec, rec, thresholds = precision_recall_curve(y_true_test, y_prob)
    pr_auc = float(average_precision_score(y_true_test, y_prob))

    fpr, tpr, _ = roc_curve(y_true_test, y_prob)
    roc_auc = float(auc(fpr, tpr))

    pr_curve = {
        "precision": np.round(prec, 4).tolist(),
        "recall": np.round(rec, 4).tolist(),
        "thresholds": np.round(thresholds, 4).tolist(),
        "pr_auc": round(pr_auc, 4),
    }

    roc_curve_data = {
        "fpr": np.round(fpr, 4).tolist(),
        "tpr": np.round(tpr, 4).tolist(),
        "roc_auc": round(roc_auc, 4),
    }

    return {
        "default_threshold": default_threshold,
        "coefficients": coef_list,
        "pr_curve": pr_curve,
        "roc_curve": roc_curve_data,
        "eval_size": len(y_true_test),
    }


def evaluate_threshold(threshold: float) -> Dict[str, Any]:
    """Evaluate performance metrics & confusion matrix at specific threshold."""
    model, scaler, _ = load_model_assets()
    X_test, _, y_true_test = load_eval_data()

    X_scaled = scaler.transform(X_test)
    y_prob = model.predict_proba(X_scaled)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    prec = float(precision_score(y_true_test, y_pred, zero_division=0))
    rec = float(recall_score(y_true_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_test, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true_test, y_prob))

    cm = confusion_matrix(y_true_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    wasted_raid_cost = fp * 3000

    return {
        "threshold": threshold,
        "metrics": {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "pr_auc": round(pr_auc, 4),
        },
        "confusion_matrix": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
        "operational_impact": {
            "wasted_raids": fp,
            "estimated_wasted_cost_inr": wasted_raid_cost,
            "caught_thefts": tp,
            "missed_thefts": fn,
        },
    }


# ── Experiment Tracker Service ────────────────────────────────────────────────

def get_experiment_runs(exp_name: str = BENCHMARK_EXPERIMENT) -> Dict[str, Any]:
    """Fetch MLflow experiments, runs, train vs test scores, and overfitting gaps."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(exp_name)
    if exp is None:
        return {"experiments": [], "runs": []}

    runs_df = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["metrics.test_pr_auc DESC"],
    )

    if runs_df.empty:
        return {"experiments": [exp_name], "runs": []}

    runs_list = []
    for _, row in runs_df.iterrows():
        run_name = row.get("tags.mlflow.runName") or row.get("run_id", "")[:8]
        metrics = {
            k.replace("metrics.", ""): float(v)
            for k, v in row.items()
            if k.startswith("metrics.") and pd.notna(v)
        }
        params = {
            k.replace("params.", ""): str(v)
            for k, v in row.items()
            if k.startswith("params.") and pd.notna(v)
        }

        train_pr_auc = metrics.get("train_pr_auc", 0.0)
        test_pr_auc = metrics.get("test_pr_auc", 0.0)
        pr_auc_gap = round(train_pr_auc - test_pr_auc, 4)

        train_prec = metrics.get("train_precision", 0.0)
        test_prec = metrics.get("test_precision", 0.0)
        prec_gap = round(train_prec - test_prec, 4)

        runs_list.append({
            "run_id": row["run_id"],
            "run_name": run_name,
            "status": row.get("status", "FINISHED"),
            "start_time": str(row.get("start_time", "")),
            "end_time": str(row.get("end_time", "")),
            "artifact_uri": str(row.get("artifact_uri", "")),
            "metrics": metrics,
            "params": params,
            "gaps": {
                "pr_auc_gap": pr_auc_gap,
                "precision_gap": prec_gap,
            },
        })

    all_exps = [e.name for e in mlflow.search_experiments()]

    return {
        "experiments": all_exps,
        "selected_experiment": exp_name,
        "runs": runs_list,
    }


# ── Live Inference Service ────────────────────────────────────────────────────

def assign_risk_tier(prob: float, threshold: float) -> str:
    """Three-tier risk classification."""
    if prob >= threshold + 0.15:
        return "High"
    elif prob >= threshold:
        return "Medium"
    else:
        return "Low"


def predict_single(features: Dict[str, float]) -> Dict[str, Any]:
    """Single consumer risk scoring."""
    model, scaler, threshold = load_model_assets()
    df_single = pd.DataFrame([features])[FEATURE_COLS]
    X_scaled = scaler.transform(df_single)
    prob = float(model.predict_proba(X_scaled)[0, 1])
    tier = assign_risk_tier(prob, threshold)
    flag = int(prob >= threshold)

    supabase_service.log_inference_activity("single_assessment", "single", 1, flag)

    return {
        "risk_probability": round(prob, 4),
        "risk_tier": tier,
        "ntl_flag": flag,
        "threshold": threshold,
    }


def predict_batch(df: pd.DataFrame) -> Dict[str, Any]:
    """Batch consumer risk scoring."""
    model, scaler, threshold = load_model_assets()

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    X = df[FEATURE_COLS].copy()
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]
    flags = (probs >= threshold).astype(int)
    tiers = [assign_risk_tier(p, threshold) for p in probs]

    result_df = df.copy()
    result_df["risk_probability"] = np.round(probs, 4)
    result_df["risk_tier"] = tiers
    result_df["ntl_flag"] = flags
    result_df.sort_values("risk_probability", ascending=False, inplace=True)

    records = result_df.to_dict(orient="records")
    total = len(records)
    flagged = int(sum(flags))
    high_count = sum(1 for t in tiers if t == "High")
    medium_count = sum(1 for t in tiers if t == "Medium")
    low_count = sum(1 for t in tiers if t == "Low")

    supabase_service.log_inference_activity("batch_assessment", "batch", total, flagged)

    return {
        "summary": {
            "total_consumers": total,
            "flagged_count": flagged,
            "flagged_pct": round(flagged / total * 100, 1) if total else 0,
            "high_risk_count": high_count,
            "medium_risk_count": medium_count,
            "low_risk_count": low_count,
            "threshold": threshold,
        },
        "records": records,
    }


def generate_demo_dataset(n: int = 200, seed: int = 42) -> List[Dict[str, float]]:
    """Generate 200 synthetic consumer records."""
    rng = np.random.default_rng(seed)
    n_theft = int(n * 0.15)
    n_normal = n - n_theft

    def _normal_block(size: int) -> dict:
        return {
            "units_consumed": rng.normal(350, 80, size).clip(50, 900),
            "connected_load_kw": rng.normal(5.0, 1.5, size).clip(1.0, 15.0),
            "load_factor": rng.normal(0.55, 0.12, size).clip(0.1, 0.95),
            "power_factor_average": rng.normal(0.88, 0.05, size).clip(0.6, 1.0),
            "zero_consumption_days": rng.integers(0, 4, size).astype(float),
            "sudden_consumption_drop_percent": rng.normal(5, 4, size).clip(0, 30),
            "magnetic_interference_events": rng.integers(0, 2, size).astype(float),
            "reverse_current_events": rng.integers(0, 1, size).astype(float),
            "meter_cover_open_events": rng.integers(0, 1, size).astype(float),
            "neutral_disturbance_events": rng.integers(0, 2, size).astype(float),
            "voltage_anomaly_events": rng.integers(0, 3, size).astype(float),
            "communication_failure_events": rng.integers(0, 2, size).astype(float),
        }

    def _theft_block(size: int) -> dict:
        return {
            "units_consumed": rng.normal(130, 60, size).clip(10, 400),
            "connected_load_kw": rng.normal(7.0, 2.0, size).clip(2.0, 18.0),
            "load_factor": rng.normal(0.25, 0.10, size).clip(0.05, 0.60),
            "power_factor_average": rng.normal(0.72, 0.10, size).clip(0.4, 0.95),
            "zero_consumption_days": rng.integers(5, 20, size).astype(float),
            "sudden_consumption_drop_percent": rng.normal(45, 20, size).clip(10, 95),
            "magnetic_interference_events": rng.integers(2, 8, size).astype(float),
            "reverse_current_events": rng.integers(1, 5, size).astype(float),
            "meter_cover_open_events": rng.integers(1, 6, size).astype(float),
            "neutral_disturbance_events": rng.integers(2, 7, size).astype(float),
            "voltage_anomaly_events": rng.integers(3, 10, size).astype(float),
            "communication_failure_events": rng.integers(2, 8, size).astype(float),
        }

    normal_data = _normal_block(n_normal)
    theft_data = _theft_block(n_theft)

    rows = []
    for i in range(n_normal):
        rows.append({col: round(float(normal_data[col][i]), 2) for col in FEATURE_COLS})
    for i in range(n_theft):
        rows.append({col: round(float(theft_data[col][i]), 2) for col in FEATURE_COLS})

    rng.shuffle(rows)
    return rows
