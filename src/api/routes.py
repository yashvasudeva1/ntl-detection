"""
routes.py - FastAPI route handlers for TPDDL NTL Detection Portal.
"""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.api.services import (
    FEATURE_COLS,
    authenticate_user,
    evaluate_threshold,
    generate_captcha,
    generate_demo_dataset,
    get_experiment_runs,
    get_explorer_data,
    get_model_intelligence,
    get_overview_data,
    predict_batch,
    predict_single,
)

router = APIRouter(prefix="/api")


# ── Schemas ───────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    email: str = Field(..., description="Official employee email address (@tatapower-ddl.com)")
    password: str = Field(..., description="Password")
    captcha_id: str = Field(..., description="CAPTCHA challenge ID")
    captcha_answer: str = Field(..., description="User entered CAPTCHA answer")


class SingleInferenceRequest(BaseModel):
    units_consumed: float = Field(..., description="Monthly units consumed (kWh)")
    connected_load_kw: float = Field(..., description="Sanctioned load (kW)")
    load_factor: float = Field(..., description="Load factor ratio")
    power_factor_average: float = Field(..., description="Average power factor")
    zero_consumption_days: float = Field(..., description="Zero consumption days count")
    sudden_consumption_drop_percent: float = Field(..., description="Drop percent")
    magnetic_interference_events: float = Field(..., description="Magnetic tamper events")
    reverse_current_events: float = Field(..., description="Reverse current events")
    meter_cover_open_events: float = Field(..., description="Meter cover open events")
    neutral_disturbance_events: float = Field(..., description="Neutral disturbance events")
    voltage_anomaly_events: float = Field(..., description="Voltage anomaly events")
    communication_failure_events: float = Field(..., description="Comm failure events")


class ThresholdEvalRequest(BaseModel):
    threshold: float = Field(..., ge=0.01, le=0.99, description="Decision threshold slider value")


# ── Authentication & CAPTCHA Endpoints ────────────────────────────────────────

@router.get("/auth/captcha")
def captcha_endpoint() -> Dict[str, str]:
    """Generate a new SVG CAPTCHA challenge."""
    return generate_captcha()


@router.post("/auth/login")
def login_endpoint(payload: LoginRequest) -> Dict[str, Any]:
    """Authenticate official @tatapower-ddl.com employee credentials and CAPTCHA challenge."""
    result = authenticate_user(
        email=payload.email,
        password=payload.password,
        captcha_id=payload.captcha_id,
        captcha_answer=payload.captcha_answer,
    )
    if not result["success"]:
        raise HTTPException(
            status_code=400,
            detail={
                "message": result["message"],
                "error_field": result.get("error_field", "email")
            }
        )
    return result


# ── Operational Endpoints ─────────────────────────────────────────────────────

@router.get("/overview")
def overview_endpoint() -> Dict[str, Any]:
    """Return overview KPIs, model card metadata, business context, and Supabase status."""
    return get_overview_data()


@router.get("/data/explorer")
def data_explorer_endpoint() -> Dict[str, Any]:
    """Return dataset statistics, correlation matrix, distributions, and theft profiles."""
    return get_explorer_data()


@router.get("/model/intelligence")
def model_intelligence_endpoint() -> Dict[str, Any]:
    """Return feature coefficients, PR curve, ROC curve, and default evaluation state."""
    return get_model_intelligence()


@router.post("/model/threshold-eval")
def threshold_eval_endpoint(payload: ThresholdEvalRequest) -> Dict[str, Any]:
    """Dynamically evaluate model performance and operational impact for a given threshold."""
    return evaluate_threshold(payload.threshold)


@router.get("/experiments/runs")
def experiment_runs_endpoint(experiment: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Fetch MLflow experiments, runs leaderboard, train vs test metrics, and overfitting diagnostics."""
    exp_name = experiment or "NTL_Detection_Benchmarking"
    return get_experiment_runs(exp_name)


@router.post("/inference/single")
def inference_single_endpoint(payload: SingleInferenceRequest) -> Dict[str, Any]:
    """Evaluate single consumer risk probability, risk tier, and NTL flag."""
    return predict_single(payload.dict())


@router.post("/inference/batch")
async def inference_batch_endpoint(file: Optional[UploadFile] = File(None)) -> Dict[str, Any]:
    """Batch consumer risk scoring from CSV upload."""
    if file is None:
        raise HTTPException(status_code=400, detail="Please upload a valid CSV file.")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file format: {str(e)}")

    try:
        return predict_batch(df)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")


@router.get("/inference/demo")
def inference_demo_endpoint() -> Dict[str, Any]:
    """Generate and score 200 demo consumer records."""
    demo_rows = generate_demo_dataset(n=200)
    df_demo = pd.DataFrame(demo_rows)
    return predict_batch(df_demo)
