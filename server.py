"""Starlette/Uvicorn backend for FraudShield AI — Full-Featured Dark-Mode Web App & Admin Console.

Features:
1. Real ML predictions (read-only LightGBM Booster inference)
2. Risk score & prevention decisions (customizable thresholds, What-If, customer guidance)
3. Dual Explainable AI: Native LightGBM TreeSHAP + real LimeTabularExplainer (LIME)
4. Full Transaction History (SQLite-backed with search, type, tier, date filters)
5. Model Performance Evaluation & Model Card
6. Dashboard Analytics API (/api/analytics)
7. CSV Batch Detection (vectorized scoring + TreeSHAP)
8. Fraud Alerts Workflow (flagged queue with analyst statuses & notes)
9. PDF & CSV Report Generation (single transaction, alerts summary, batch run)
10. Admin Authentication (salted PBKDF2-HMAC-SHA256 + HttpOnly session cookie) & Audit Logs
"""

from __future__ import annotations

import contextlib
import csv
import io
import os

# Prevent OpenMP / OpenBLAS thread deadlocks on single-vCPU cloud containers (e.g. Render Free tier).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alerts_store import (
    DEFAULT_DB_PATH,
    VALID_ALERT_STATUSES,
    clear_alerts,
    delete_alert,
    export_alerts_csv,
    get_alert,
    get_analytics_data,
    get_summary_counts,
    init_db,
    list_alerts,
    update_alert,
    upsert_alert,
)
from src.auth_store import (
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    SESSION_COOKIE_NAME,
    SESSION_TTL_HOURS,
    authenticate_user,
    change_password,
    create_user,
    delete_user,
    export_audit_logs_csv,
    get_audit_actions,
    get_session_user,
    init_auth_db,
    list_audit_logs,
    list_users,
    log_audit,
    revoke_session,
)
from src.explain import (
    FEATURE_DISPLAY_NAMES,
    build_plain_english_reasons,
    explain_with_lime,
    explain_with_shap,
)
from src.reports import (
    build_alerts_pdf,
    build_batch_pdf,
    build_transaction_csv,
    build_transaction_pdf,
)
from src.risk_engine import (
    build_customer_guidance,
    evaluate_risk,
    validate_thresholds,
)
from src.utils import (
    INPUT_COLUMNS,
    TRANSACTION_TYPES,
    ArtifactsBundle,
    align_features,
    extract_native_booster,
    get_model_metadata,
    load_artifacts,
    predict_fraud_proba,
    prepare_input_df,
    validate_input_columns,
    validate_transaction_inputs,
)

WEB_DIR = PROJECT_ROOT / "web"
WHITELISTED_PLOTS = {
    "confusion_matrix.png",
    "confusion_matrix_opt.png",
    "pr_curve.png",
    "roc_curve.png",
    "threshold_curve.png",
}
MAX_BATCH_ROWS = 5000

_STATE: dict[str, Any] = {
    "bundle": None,
    "meta": None,
}


def _load_bundle() -> ArtifactsBundle:
    """Load pre-trained artifacts read-only once and cache them in memory."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = load_artifacts()
    _STATE["bundle"] = bundle
    _STATE["meta"] = get_model_metadata(bundle)
    return bundle


def _get_bundle() -> ArtifactsBundle:
    bundle = _STATE.get("bundle")
    if bundle is None:
        return _load_bundle()
    return bundle


def _close_fig(fig: Any) -> None:
    if fig is not None:
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:
            pass


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return float(default)
    return max(0.0, parsed)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if fwd:
        return fwd
    if request.client and request.client.host:
        return str(request.client.host)
    return ""


def _extract_token(request: Request) -> str | None:
    cookie_tok = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    auth_hdr = request.headers.get("authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return None


def _current_user(request: Request) -> dict[str, Any] | None:
    return get_session_user(_extract_token(request))


def _require_auth(request: Request, *, admin_only: bool = False) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    user = _current_user(request)
    if user is None:
        return None, JSONResponse(
            {"error": "Authentication required. Please sign in to continue.", "auth_required": True},
            status_code=401,
        )
    if admin_only and user.get("role") != "admin":
        return None, JSONResponse(
            {"error": "Administrator privileges are required for this action.", "forbidden": True},
            status_code=403,
        )
    return user, None


def _format_contributions(contributions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in contributions:
        feat = str(item.get("feature", ""))
        entry: dict[str, Any] = {
            "feature": feat,
            "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
            "value": float(item.get("value", 0.0)),
            "raw_value": float(item["raw_value"]) if item.get("raw_value") is not None else None,
            "contribution": float(item.get("contribution", 0.0)),
            "direction": str(item.get("direction", "")),
        }
        if item.get("rule"):
            entry["rule"] = str(item["rule"])
        out.append(entry)
    return out


def _build_model_card(bundle: ArtifactsBundle) -> dict[str, Any]:
    meta = _STATE.get("meta") or get_model_metadata(bundle)
    return {
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "feature_count": meta["feature_count"],
        "feature_names": meta.get("feature_names", []),
        "metrics": {
            "PR_AUC": meta.get("pr_auc"),
            "ROC_AUC": meta.get("roc_auc"),
            "Recall": meta.get("recall"),
            "Precision": meta.get("precision"),
            "F1": meta.get("f1"),
            "Accuracy": meta.get("accuracy"),
        },
        "artifacts_loaded": [name for name, ok in bundle.artifact_status.items() if ok],
        "explainability": (
            "Dual XAI: Native LightGBM TreeSHAP (pred_contrib=True) for exact additive log-odds "
            "attributions plus LimeTabularExplainer (LIME) local surrogate rule explanations."
        ),
        "data_limitations": [
            "Trained on a synthetic PaySim-style mobile money dataset rather than live banking traffic.",
            "Severe class imbalance means Precision is lower than ROC-AUC; PR-AUC is prioritized for model selection.",
            "Training sample time steps are heavily concentrated in early hours (e.g., step ≈ 1–12), so very large step numbers can shift predictions.",
        ],
        "human_in_the_loop": (
            "Risk tiers are decision-support signals, not final determinations. Always combine "
            "alerts with analyst review, customer OTP/2FA verification, and account history before blocking funds."
        ),
        "read_only_note": "Inference-only runtime: models/best_model.pkl is loaded read-only and never overwritten.",
        "alerts_db": str(DEFAULT_DB_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


def _compute_what_if(
    bundle: ArtifactsBundle,
    raw_tx: dict[str, Any],
    base_prob: float,
    low_threshold: float,
    high_threshold: float,
) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    amount = float(raw_tx["amount"])
    old_org = float(raw_tx["oldbalanceOrg"])
    new_org = float(raw_tx["newbalanceOrig"])
    tx_type = str(raw_tx["type"]).upper()

    def _probe(title: str, description: str, candidate: dict[str, Any]) -> None:
        scaled = prepare_input_df(candidate, bundle.feature_names or [], bundle.scaler)
        new_prob = float(predict_fraud_proba(bundle.model, scaled)[0])
        new_risk = evaluate_risk(new_prob, low_threshold=low_threshold, high_threshold=high_threshold)
        delta_pct = round((new_prob - base_prob) * 100.0, 2)
        direction_word = "drops" if delta_pct < -0.05 else ("increases" if delta_pct > 0.05 else "changes minimally")
        scenarios.append(
            {
                "scenario": title,
                "description": description,
                "new_probability": round(new_prob, 6),
                "delta_percentage_points": delta_pct,
                "new_tier": new_risk["tier"],
                "summary": (
                    f"Risk {direction_word} from {base_prob:.1%} to {new_prob:.1%} "
                    f"({delta_pct:+.1f} pts → {new_risk['tier']} RISK)."
                ),
            }
        )

    if amount > 1.0:
        half_amount = round(amount * 0.5, 2)
        cand = dict(raw_tx)
        cand["amount"] = half_amount
        cand["newbalanceOrig"] = round(old_org + half_amount if tx_type == "CASH_IN" else max(0.0, old_org - half_amount), 2)
        _probe(
            "Reduce Amount by 50%",
            f"Lower transaction amount from ${amount:,.2f} to ${half_amount:,.2f} with consistent origin balance.",
            cand,
        )

    expected_new_org = round(old_org + amount if tx_type == "CASH_IN" else max(0.0, old_org - amount), 2)
    if abs(expected_new_org - new_org) > max(1.0, 0.01 * amount):
        cand = dict(raw_tx)
        cand["newbalanceOrig"] = expected_new_org
        _probe(
            "Make Origin Balance Consistent",
            f"Set Origin New Balance to ${expected_new_org:,.2f} to match {old_org:,.2f} vs ${amount:,.2f}.",
            cand,
        )

    if old_org > 0 and new_org == 0.0 and tx_type != "CASH_IN":
        keep_amt = round(old_org * 0.75, 2)
        remaining = round(old_org - keep_amt, 2)
        cand = dict(raw_tx)
        cand["amount"] = keep_amt
        cand["newbalanceOrig"] = remaining
        _probe(
            "Keep 25% Origin Balance Cushion",
            f"Retain ${remaining:,.2f} in origin account instead of draining to $0.00.",
            cand,
        )

    if tx_type in {"TRANSFER", "CASH_OUT"} and base_prob >= low_threshold:
        cand = dict(raw_tx)
        cand["type"] = "PAYMENT"
        _probe(
            "If Treated as PAYMENT Type",
            "Diagnostic check showing how strongly the transaction channel affects model risk.",
            cand,
        )

    scenarios.sort(key=lambda item: item["delta_percentage_points"])
    return scenarios[:3]


def _score_single_core(
    bundle: ArtifactsBundle,
    payload: dict[str, Any],
    *,
    persist: bool = True,
    include_lime: bool = True,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Validate, score, explain (TreeSHAP + LIME), compute What-If, and optionally persist."""
    t0 = time.perf_counter()
    if not bundle.is_ready:
        return None, JSONResponse(
            {
                "error": "Model artifacts are not loaded. Check models/ directory.",
                "missing_required": bundle.missing_required,
            },
            status_code=503,
        )

    tx_id = str(payload.get("transaction_id") or "").strip()
    if not tx_id:
        tx_id = f"TXN-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    timestamp = str(payload.get("timestamp") or "").strip()
    if not timestamp:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    tx_type = str(payload.get("type") or "TRANSFER").strip().upper()
    if tx_type not in TRANSACTION_TYPES:
        return None, JSONResponse(
            {"error": f"Unsupported transaction type '{tx_type}'. Expected one of {TRANSACTION_TYPES}."},
            status_code=400,
        )

    try:
        low_threshold, high_threshold = validate_thresholds(
            payload.get("low_threshold", 0.30),
            payload.get("high_threshold", 0.70),
        )
    except ValueError as exc:
        return None, JSONResponse({"error": str(exc)}, status_code=400)

    sanitized_nums, input_warnings = validate_transaction_inputs({**payload, "type": tx_type})

    raw_step = payload.get("step", 1)
    try:
        step_val = int(round(float(raw_step)))
    except (TypeError, ValueError):
        step_val = 1
        input_warnings.append(
            {
                "code": "invalid_step",
                "severity": "warning",
                "field": "step",
                "message": f"Time Step '{raw_step}' was invalid; defaulted to 1.",
            }
        )
    if step_val < 1:
        input_warnings.append(
            {
                "code": "negative_step",
                "severity": "warning",
                "field": "step",
                "message": f"Time Step ({step_val}) should be ≥ 1; scored using 1.",
            }
        )
        step_val = 1

    top_k = max(3, min(12, int(_to_float(payload.get("top_k", 8), 8))))

    raw_tx = {
        "transaction_id": tx_id,
        "timestamp": timestamp,
        "step": step_val,
        "type": tx_type,
        "amount": sanitized_nums["amount"],
        "oldbalanceOrg": sanitized_nums["oldbalanceOrg"],
        "newbalanceOrig": sanitized_nums["newbalanceOrig"],
        "oldbalanceDest": sanitized_nums["oldbalanceDest"],
        "newbalanceDest": sanitized_nums["newbalanceDest"],
    }

    try:
        aligned_df = align_features(raw_tx, bundle.feature_names or [])
        scaled_df = prepare_input_df(raw_tx, bundle.feature_names or [], bundle.scaler)
        probability = float(predict_fraud_proba(bundle.model, scaled_df)[0])
        risk = evaluate_risk(probability, low_threshold=low_threshold, high_threshold=high_threshold)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_result = explain_with_shap(
                model=bundle.model,
                X_scaled_row=scaled_df,
                feature_names=bundle.feature_names or [],
                background_df=bundle.background_df,
                top_k=top_k,
                raw_values=aligned_df,
            )
            _close_fig(shap_result.get("figure"))

            shap_contribs = _format_contributions(shap_result.get("contributions") or [])
            shap_reasons = build_plain_english_reasons(shap_contribs, raw_tx, risk, max_reasons=4)

            shap_payload = {
                "method": "SHAP",
                "explainer_type": shap_result.get("explainer_type", "Unknown"),
                "base_value": shap_result.get("base_value"),
                "warning": shap_result.get("warning"),
                "reasons": shap_reasons,
                "contributions": shap_contribs,
            }

            lime_payload: dict[str, Any] | None = None
            if include_lime:
                lime_result = explain_with_lime(
                    model=bundle.model,
                    X_scaled_row=scaled_df,
                    feature_names=bundle.feature_names or [],
                    background_df=bundle.background_df,
                    top_k=top_k,
                    raw_values=aligned_df,
                )
                _close_fig(lime_result.get("figure"))
                lime_contribs = _format_contributions(lime_result.get("contributions") or [])
                lime_reasons = build_plain_english_reasons(lime_contribs, raw_tx, risk, max_reasons=4)
                lime_payload = {
                    "method": "LIME",
                    "explainer_type": lime_result.get("explainer_type", "LimeTabularExplainer"),
                    "base_value": lime_result.get("base_value"),
                    "warning": lime_result.get("warning"),
                    "reasons": lime_reasons,
                    "contributions": lime_contribs,
                }

        guidance = build_customer_guidance(risk, raw_tx)
        what_if = _compute_what_if(bundle, raw_tx, probability, low_threshold, high_threshold)
    except Exception as exc:
        return None, JSONResponse({"error": f"Scoring failed: {exc}"}, status_code=500)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    meta = _STATE.get("meta") or get_model_metadata(bundle)

    origin_delta = round(raw_tx["oldbalanceOrg"] - raw_tx["newbalanceOrig"], 2)
    dest_delta = round(raw_tx["newbalanceDest"] - raw_tx["oldbalanceDest"], 2)

    result = {
        "transaction": raw_tx,
        "risk": risk,
        "warnings": input_warnings,
        "insights": {
            "confidence": risk["confidence"],
            "processing_time_ms": elapsed_ms,
            "model_name": meta["model_name"],
            "model_version": meta["model_version"],
            "status_badge": risk["status_badge"],
            "feature_count": meta["feature_count"],
            "pr_auc": meta["pr_auc"],
        },
        "explanation": shap_payload,
        "explanations": {
            "shap": shap_payload,
            "lime": lime_payload,
        },
        "what_if": what_if,
        "guidance": guidance,
        "diagnostics": {
            "origin_balance_drop": origin_delta,
            "destination_balance_gain": dest_delta,
            "origin_mismatch": round(origin_delta - raw_tx["amount"], 2),
            "destination_mismatch": round(dest_delta - raw_tx["amount"], 2),
        },
        "alert_status": risk["default_alert_status"],
        "notes": "",
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
    }

    if persist:
        saved = upsert_alert(result)
        result["alert_status"] = saved["status"]
        result["notes"] = saved["notes"]

    return result, None


# ---------------------------------------------------------------------------
# Public / Core Routes
# ---------------------------------------------------------------------------
async def index(_request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


async def health(request: Request) -> JSONResponse:
    bundle = _get_bundle()
    meta = _STATE.get("meta") or get_model_metadata(bundle)
    user = _current_user(request)
    return JSONResponse(
        {
            "status": "ok",
            "is_ready": bundle.is_ready,
            "missing_required": bundle.missing_required,
            "missing_optional": bundle.missing_optional,
            "load_errors": bundle.load_errors,
            "artifact_status": bundle.artifact_status,
            "model": meta,
            "model_card": _build_model_card(bundle),
            "alerts_summary": get_summary_counts(),
            "transaction_types": TRANSACTION_TYPES,
            "auth_user": user,
            "default_admin_hint": DEFAULT_ADMIN_USERNAME,
        }
    )


async def analytics(_request: Request) -> JSONResponse:
    return JSONResponse(get_analytics_data())


async def metrics(_request: Request) -> JSONResponse:
    bundle = _get_bundle()
    rows: list[dict[str, Any]] = []
    if bundle.metrics_df is not None and not bundle.metrics_df.empty:
        rows = bundle.metrics_df.fillna(0).to_dict(orient="records")

    plots: dict[str, str] = {}
    for plot_name in WHITELISTED_PLOTS:
        if (bundle.models_dir / plot_name).is_file():
            plots[plot_name] = f"/api/artifacts/{plot_name}"

    return JSONResponse(
        {
            "model": _STATE.get("meta") or get_model_metadata(bundle),
            "model_card": _build_model_card(bundle),
            "metrics": rows,
            "plots": plots,
        }
    )


def _threshold_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn = int(np.sum((y_true == 0) & (preds == 0)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    fn = int(np.sum((y_true == 1) & (preds == 0)))
    tp = int(np.sum((y_true == 1) & (preds == 1)))
    total = max(1, tn + fp + fn + tp)
    acc = (tp + tn) / total
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    f2 = (5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "f2": round(f2, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
    }


async def evaluate_dataset(request: Request) -> JSONResponse:
    """Evaluate the loaded read-only model on an independent labeled CSV dataset."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    bundle = _get_bundle()
    if not bundle.is_ready:
        return JSONResponse({"error": "Model artifacts are not loaded."}, status_code=503)

    try:
        form = await request.form()
    except Exception as exc:
        return JSONResponse({"error": f"Expected multipart/form-data upload: {exc}"}, status_code=400)

    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Upload a labeled CSV file under field 'file'."}, status_code=400)

    threshold = float(_to_float(form.get("threshold", 0.50), 0.50))
    threshold = max(0.01, min(0.99, threshold))

    raw_bytes = await upload.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return JSONResponse({"error": f"Failed to parse CSV: {exc}"}, status_code=400)

    if df.empty:
        return JSONResponse({"error": "Uploaded CSV file is empty."}, status_code=400)

    df.columns = [str(c).strip() for c in df.columns]
    is_valid, missing_cols = validate_input_columns(df)
    if not is_valid:
        return JSONResponse({"error": f"Missing required PaySim columns: {missing_cols}"}, status_code=400)
    if "isFraud" not in df.columns:
        return JSONResponse({"error": "Independent evaluation CSV must include the target column 'isFraud' (0/1)."}, status_code=400)

    truncated = False
    max_eval = 50000
    if len(df) > max_eval:
        df = df.head(max_eval).copy()
        truncated = True

    df["isFraud"] = pd.to_numeric(df["isFraud"], errors="coerce")
    df = df.dropna(subset=["isFraud"]).copy()
    df["isFraud"] = df["isFraud"].astype(int)
    df = df[df["isFraud"].isin([0, 1])].copy()
    if df.empty:
        return JSONResponse({"error": "No valid binary isFraud (0/1) rows found."}, status_code=400)

    y_true = df["isFraud"].to_numpy(dtype=int)
    feature_names = bundle.feature_names or []
    scaled_df = prepare_input_df(df, feature_names, bundle.scaler)
    probs = predict_fraud_proba(bundle.model, scaled_df)

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = round(float(roc_auc_score(y_true, probs)), 6) if has_both_classes else None
    pr_auc = round(float(average_precision_score(y_true, probs)), 6) if has_both_classes else None

    sweep_thresholds = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    sweep = [_threshold_metrics(y_true, probs, t) for t in sweep_thresholds]
    fine_thresholds = [round(t, 2) for t in np.arange(0.05, 0.99, 0.01)]
    fine_sweep = [_threshold_metrics(y_true, probs, t) for t in fine_thresholds]

    at_current = _threshold_metrics(y_true, probs, threshold)
    at_default = _threshold_metrics(y_true, probs, 0.50)
    opt_f1 = max(fine_sweep, key=lambda m: (m["f1"], m["precision"], -m["fp"]))
    opt_f2 = max(fine_sweep, key=lambda m: (m["f2"], m["recall"], -m["fp"]))
    low_fpr_candidates = [m for m in fine_sweep if m["fpr"] <= 0.0025]
    opt_low_fpr = max(low_fpr_candidates, key=lambda m: (m["recall"], m["precision"])) if low_fpr_candidates else opt_f1

    fp_saved = at_default["fp"] - opt_f1["fp"]
    fp_saved_pct = round((fp_saved / at_default["fp"]) * 100.0, 1) if at_default["fp"] > 0 else 0.0

    fraud_count = int(np.sum(y_true == 1))
    legit_count = int(np.sum(y_true == 0))

    log_audit(
        "EVALUATE_DATASET",
        user=_current_user(request),
        target_type="model",
        target_id=str(getattr(upload, "filename", "test.csv")),
        details=f"rows={len(y_true)}, fraud={fraud_count}, PR-AUC={pr_auc}, ROC-AUC={roc_auc}, opt_F1_thr={opt_f1['threshold']}",
        ip_address=_client_ip(request),
    )

    return JSONResponse(
        {
            "dataset": {
                "filename": str(getattr(upload, "filename", "independent_test.csv")),
                "rows": int(len(y_true)),
                "fraud_count": fraud_count,
                "legit_count": legit_count,
                "fraud_rate_pct": round((fraud_count / len(y_true)) * 100.0, 4),
                "truncated": truncated,
            },
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "at_current": at_current,
            "at_default": at_default,
            "optimal_f1": opt_f1,
            "optimal_f2": opt_f2,
            "optimal_low_fpr": opt_low_fpr,
            "fp_reduction": {
                "default_fp": at_default["fp"],
                "optimal_fp": opt_f1["fp"],
                "fp_saved": fp_saved,
                "fp_saved_pct": fp_saved_pct,
            },
            "sweep": sweep,
        }
    )


async def artifact_plot(request: Request):
    filename = request.path_params.get("filename", "")
    if filename not in WHITELISTED_PLOTS:
        return JSONResponse({"error": "Artifact not allowed"}, status_code=404)
    bundle = _get_bundle()
    target = bundle.models_dir / filename
    if not target.is_file():
        return JSONResponse({"error": f"{filename} not found"}, status_code=404)
    return FileResponse(target, media_type="image/png")


async def reload_models(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    bundle = _load_bundle()
    meta = _STATE.get("meta") or get_model_metadata(bundle)
    log_audit(
        "RELOAD_MODELS",
        user=user,
        target_type="model",
        target_id=meta.get("model_version", ""),
        details="Reloaded model artifacts read-only from models/.",
        ip_address=_client_ip(request),
    )
    return JSONResponse(
        {
            "status": "reloaded",
            "is_ready": bundle.is_ready,
            "model": meta,
            "missing_required": bundle.missing_required,
            "load_errors": bundle.load_errors,
        }
    )


async def analyze(request: Request) -> JSONResponse:
    bundle = _get_bundle()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Expected a JSON object."}, status_code=400)

    persist = bool(payload.get("persist", True))
    include_lime = bool(payload.get("include_lime", True))
    result, err_resp = _score_single_core(bundle, payload, persist=persist, include_lime=include_lime)
    if err_resp is not None:
        return err_resp

    tx = result["transaction"]
    risk = result["risk"]
    log_audit(
        "ANALYZE_TRANSACTION",
        user=_current_user(request),
        target_type="transaction",
        target_id=tx["transaction_id"],
        details=f"{tx['type']} ${tx['amount']:,.2f} -> {risk['tier']} ({risk['probability']*100:.2f}%, {risk['decision']})",
        ip_address=_client_ip(request),
    )
    return JSONResponse(result)


# ---------------------------------------------------------------------------
# Alerts & Transaction History Endpoints (SQLite: data/alerts.db)
# ---------------------------------------------------------------------------
async def alerts_list(request: Request) -> JSONResponse:
    search = request.query_params.get("search", "")
    tier = request.query_params.get("tier", "ALL")
    status = request.query_params.get("status", "ALL")
    tx_type = request.query_params.get("type", "ALL")
    date_from = request.query_params.get("date_from", "")
    date_to = request.query_params.get("date_to", "")
    flag_only = request.query_params.get("flag_only", "false").lower() in {"1", "true", "yes"}
    limit = int(_to_float(request.query_params.get("limit", 500), 500))
    offset = int(_to_float(request.query_params.get("offset", 0), 0))

    rows = list_alerts(
        search=search,
        tier=tier,
        status=status,
        tx_type=tx_type,
        date_from=date_from,
        date_to=date_to,
        flag_only=flag_only,
        limit=limit,
        offset=offset,
        include_full_result=False,
    )
    return JSONResponse(
        {
            "alerts": rows,
            "summary": get_summary_counts(),
            "valid_statuses": list(VALID_ALERT_STATUSES),
        }
    )


async def alerts_export(request: Request) -> Response:
    search = request.query_params.get("search", "")
    tier = request.query_params.get("tier", "ALL")
    status = request.query_params.get("status", "ALL")
    tx_type = request.query_params.get("type", "ALL")
    date_from = request.query_params.get("date_from", "")
    date_to = request.query_params.get("date_to", "")
    flag_only = request.query_params.get("flag_only", "false").lower() in {"1", "true", "yes"}

    csv_text = export_alerts_csv(
        search=search,
        tier=tier,
        status=status,
        tx_type=tx_type,
        date_from=date_from,
        date_to=date_to,
        flag_only=flag_only,
    )
    log_audit(
        "EXPORT_CSV",
        user=_current_user(request),
        target_type="report",
        target_id="alerts_csv",
        details=f"tier={tier}, status={status}, type={tx_type}, flag_only={flag_only}",
        ip_address=_client_ip(request),
    )
    filename = "fraudshield_flagged_alerts.csv" if flag_only else "fraudshield_transactions_history.csv"
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def alerts_export_pdf(request: Request) -> Response:
    search = request.query_params.get("search", "")
    tier = request.query_params.get("tier", "ALL")
    status = request.query_params.get("status", "ALL")
    tx_type = request.query_params.get("type", "ALL")
    date_from = request.query_params.get("date_from", "")
    date_to = request.query_params.get("date_to", "")
    flag_only = request.query_params.get("flag_only", "false").lower() in {"1", "true", "yes"}

    rows = list_alerts(
        search=search,
        tier=tier,
        status=status,
        tx_type=tx_type,
        date_from=date_from,
        date_to=date_to,
        flag_only=flag_only,
        limit=100,
        include_full_result=False,
    )
    analytics_data = get_analytics_data()
    pdf_bytes = build_alerts_pdf(
        rows,
        analytics_data["summary"],
        analytics=analytics_data,
        filters={"search": search, "tier": tier, "status": status, "type": tx_type},
    )
    log_audit(
        "EXPORT_PDF",
        user=_current_user(request),
        target_type="report",
        target_id="alerts_pdf",
        details=f"Exported {len(rows)} rows (tier={tier}, status={status}, flag_only={flag_only})",
        ip_address=_client_ip(request),
    )
    filename = "fraudshield_alerts_report.pdf" if flag_only else "fraudshield_analytics_report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def alerts_get(request: Request) -> JSONResponse:
    tx_id = request.path_params.get("tx_id", "")
    rec = get_alert(tx_id)
    if rec is None:
        return JSONResponse({"error": f"Alert '{tx_id}' not found."}, status_code=404)
    return JSONResponse(rec)


async def alert_report_pdf(request: Request) -> Response:
    tx_id = request.path_params.get("tx_id", "")
    rec = get_alert(tx_id)
    if rec is None:
        return JSONResponse({"error": f"Alert '{tx_id}' not found."}, status_code=404)
    payload = rec.get("full_result") or {
        "transaction": rec["transaction"],
        "risk": rec["risk"],
        "alert_status": rec["status"],
        "warnings": rec.get("warnings") or [],
    }
    pdf_bytes = build_transaction_pdf(payload)
    log_audit(
        "EXPORT_PDF",
        user=_current_user(request),
        target_type="transaction",
        target_id=tx_id,
        details="Downloaded single-transaction XAI investigation PDF.",
        ip_address=_client_ip(request),
    )
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tx_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="fraudshield_{safe_name}.pdf"'},
    )


async def alert_report_csv(request: Request) -> Response:
    tx_id = request.path_params.get("tx_id", "")
    rec = get_alert(tx_id)
    if rec is None:
        return JSONResponse({"error": f"Alert '{tx_id}' not found."}, status_code=404)
    payload = rec.get("full_result") or {
        "transaction": rec["transaction"],
        "risk": rec["risk"],
        "alert_status": rec["status"],
    }
    csv_text = build_transaction_csv(payload)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tx_id)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="fraudshield_{safe_name}.csv"'},
    )


async def report_transaction_pdf(request: Request) -> Response:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Expected a JSON object."}, status_code=400)
    tx_id = str((payload.get("transaction") or {}).get("transaction_id") or "analysis")
    pdf_bytes = build_transaction_pdf(payload)
    log_audit(
        "EXPORT_PDF",
        user=_current_user(request),
        target_type="transaction",
        target_id=tx_id,
        details="Generated on-demand transaction XAI PDF report.",
        ip_address=_client_ip(request),
    )
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tx_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="fraudshield_{safe_name}.pdf"'},
    )


async def report_transaction_csv(request: Request) -> Response:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    tx_id = str((payload.get("transaction") or {}).get("transaction_id") or "analysis")
    csv_text = build_transaction_csv(payload)
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tx_id)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="fraudshield_{safe_name}.csv"'},
    )


async def alerts_update(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=False)
    if err is not None:
        return err
    tx_id = request.path_params.get("tx_id", "")
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Expected a JSON object."}, status_code=400)

    status_val = payload.get("status") if "status" in payload else None
    notes_val = payload.get("notes") if "notes" in payload else None
    try:
        updated = update_alert(tx_id, status=status_val, notes=notes_val)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if updated is None:
        return JSONResponse({"error": f"Alert '{tx_id}' not found."}, status_code=404)

    details_parts = []
    if status_val is not None:
        details_parts.append(f"status -> {status_val}")
    if notes_val is not None:
        details_parts.append(f"note updated ({len(str(notes_val))} chars)")
    log_audit(
        "UPDATE_ALERT",
        user=user,
        target_type="alert",
        target_id=tx_id,
        details=", ".join(details_parts) or "alert updated",
        ip_address=_client_ip(request),
    )
    return JSONResponse({"alert": updated, "summary": get_summary_counts()})


async def alerts_delete_one(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    tx_id = request.path_params.get("tx_id", "")
    deleted = delete_alert(tx_id)
    if not deleted:
        return JSONResponse({"error": f"Alert '{tx_id}' not found."}, status_code=404)
    log_audit(
        "DELETE_ALERT",
        user=user,
        target_type="alert",
        target_id=tx_id,
        details="Deleted alert record from SQLite.",
        ip_address=_client_ip(request),
    )
    return JSONResponse({"deleted": tx_id, "summary": get_summary_counts()})


async def alerts_clear(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    count = clear_alerts()
    log_audit(
        "CLEAR_ALERTS",
        user=user,
        target_type="alerts",
        target_id="ALL",
        details=f"Cleared {count} persisted transaction/alert record(s).",
        ip_address=_client_ip(request),
    )
    return JSONResponse({"cleared": count, "summary": get_summary_counts()})


# ---------------------------------------------------------------------------
# CSV Batch Scoring & Export Endpoints
# ---------------------------------------------------------------------------
async def batch_sample(_request: Request) -> Response:
    sample_rows = [
        ("TXN-SAMPLE-1001", "2026-12-22 09:15", 45, "PAYMENT", 420.50, 12450.00, 12029.50, 0.00, 0.00),
        ("TXN-SAMPLE-1002", "2026-12-22 10:02", 12, "CASH_IN", 3500.00, 8200.00, 11700.00, 45000.00, 41500.00),
        ("TXN-SAMPLE-1003", "2026-12-22 11:30", 8, "DEBIT", 850.00, 5400.00, 4550.00, 19000.00, 19850.00),
        ("TXN-SAMPLE-9001", "2026-12-22 12:11", 1, "TRANSFER", 181000.00, 181000.00, 0.00, 0.00, 0.00),
        ("TXN-SAMPLE-9002", "2026-12-22 13:45", 380, "CASH_OUT", 950000.00, 950000.00, 0.00, 21182.00, 971182.00),
    ]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["transaction_id", "timestamp", *INPUT_COLUMNS])
    writer.writerows(sample_rows)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="sample_transactions.csv"'},
    )


async def batch_score(request: Request) -> JSONResponse:
    t0 = time.perf_counter()
    bundle = _get_bundle()
    if not bundle.is_ready:
        return JSONResponse(
            {"error": "Model artifacts are not loaded.", "missing_required": bundle.missing_required},
            status_code=503,
        )

    try:
        form = await request.form()
    except Exception as exc:
        return JSONResponse({"error": f"Expected multipart/form-data upload: {exc}"}, status_code=400)

    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "No CSV file uploaded under field 'file'."}, status_code=400)

    try:
        low_threshold, high_threshold = validate_thresholds(
            form.get("low_threshold", 0.30),
            form.get("high_threshold", 0.70),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    persist_flagged = str(form.get("persist_alerts", "false")).strip().lower() in {"1", "true", "yes", "on"}

    raw_bytes = await upload.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return JSONResponse({"error": f"Failed to parse CSV file: {exc}"}, status_code=400)

    if df.empty:
        return JSONResponse({"error": "Uploaded CSV file is empty."}, status_code=400)

    df.columns = [str(c).strip() for c in df.columns]
    is_valid, missing_cols = validate_input_columns(df)
    if not is_valid:
        return JSONResponse(
            {"error": f"CSV is missing required PaySim columns: {missing_cols}"},
            status_code=400,
        )

    truncated = False
    if len(df) > MAX_BATCH_ROWS:
        df = df.head(MAX_BATCH_ROWS).copy()
        truncated = True

    feature_names = bundle.feature_names or []
    sanitized_rows: list[dict[str, Any]] = []
    row_warnings_list: list[list[dict[str, str]]] = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    for idx, raw_row in df.iterrows():
        row_dict = raw_row.to_dict()
        tx_id = str(row_dict.get("transaction_id") or "").strip()
        if not tx_id or tx_id.lower() == "nan":
            tx_id = f"BATCH-{datetime.now().strftime('%H%M%S')}-{idx + 1:04d}"
        ts = str(row_dict.get("timestamp") or "").strip()
        if not ts or ts.lower() == "nan":
            ts = now_str
        tx_type = str(row_dict.get("type") or "TRANSFER").strip().upper()
        if tx_type not in TRANSACTION_TYPES:
            tx_type = "TRANSFER"
        nums, warns = validate_transaction_inputs({**row_dict, "type": tx_type})
        if str(row_dict.get("type") or "").strip().upper() not in TRANSACTION_TYPES:
            warns.append(
                {
                    "code": "invalid_type",
                    "severity": "warning",
                    "field": "type",
                    "message": f"Unknown type '{row_dict.get('type')}' defaulted to TRANSFER.",
                }
            )
        try:
            step_val = max(1, int(round(float(row_dict.get("step", 1)))))
        except (TypeError, ValueError):
            step_val = 1

        sanitized_rows.append(
            {
                "transaction_id": tx_id,
                "timestamp": ts,
                "step": step_val,
                "type": tx_type,
                **nums,
            }
        )
        row_warnings_list.append(warns)

    batch_df = pd.DataFrame(sanitized_rows)
    scaled_df = prepare_input_df(batch_df, feature_names, bundle.scaler)
    probs = predict_fraud_proba(bundle.model, scaled_df)

    booster = extract_native_booster(bundle.model)
    shap_matrix: np.ndarray | None = None
    if booster is not None:
        try:
            contrib_raw = np.asarray(
                booster.predict(scaled_df.to_numpy(dtype=float), pred_contrib=True),
                dtype=float,
            )
            if contrib_raw.ndim == 2 and contrib_raw.shape[1] >= len(feature_names):
                shap_matrix = contrib_raw[:, : len(feature_names)]
        except Exception:
            shap_matrix = None

    results_rows: list[dict[str, Any]] = []
    tier_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    total_warnings = 0
    persisted_count = 0

    for idx, tx in enumerate(sanitized_rows):
        prob = float(probs[idx])
        risk = evaluate_risk(prob, low_threshold=low_threshold, high_threshold=high_threshold)
        tier_counts[risk["tier"]] = tier_counts.get(risk["tier"], 0) + 1
        warns = row_warnings_list[idx]
        if warns:
            total_warnings += 1

        top_feats_str = "N/A"
        top_contribs: list[dict[str, Any]] = []
        if shap_matrix is not None:
            vec = shap_matrix[idx]
            order = np.argsort(np.abs(vec))[::-1][:3]
            parts = []
            for f_idx in order:
                feat = feature_names[int(f_idx)]
                val = float(vec[int(f_idx)])
                label = FEATURE_DISPLAY_NAMES.get(feat, feat)
                parts.append(f"{label} ({val:+.3f})")
                top_contribs.append({"feature": feat, "label": label, "contribution": round(val, 4)})
            top_feats_str = "; ".join(parts)

        warn_summary = "; ".join(w["message"] for w in warns)
        row_out = {
            **tx,
            "fraud_probability": round(prob, 6),
            "risk_score": risk["risk_score"],
            "risk_tier": risk["tier"],
            "decision": risk["decision"],
            "top_shap_features": top_feats_str,
            "warnings_count": len(warns),
            "warnings_summary": warn_summary,
        }
        results_rows.append(row_out)

        if persist_flagged and risk["tier"] in {"HIGH", "MEDIUM"}:
            alert_payload = {
                "transaction": tx,
                "risk": risk,
                "warnings": warns,
                "explanation": {
                    "method": "SHAP",
                    "explainer_type": "LightGBM Native TreeSHAP",
                    "reasons": build_plain_english_reasons(top_contribs, tx, risk, max_reasons=3),
                    "contributions": top_contribs,
                },
                "guidance": build_customer_guidance(risk, tx),
                "alert_status": "Open",
                "analyzed_at": datetime.now().isoformat(timespec="seconds"),
            }
            upsert_alert(alert_payload, status="Open")
            persisted_count += 1

    csv_buf = io.StringIO()
    if results_rows:
        writer = csv.DictWriter(csv_buf, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = {
        "total": len(results_rows),
        "high": tier_counts["HIGH"],
        "medium": tier_counts["MEDIUM"],
        "low": tier_counts["LOW"],
        "rows_with_warnings": total_warnings,
        "processing_time_ms": elapsed_ms,
        "persisted_count": persisted_count,
        "truncated": truncated,
        "max_batch_rows": MAX_BATCH_ROWS,
    }
    log_audit(
        "BATCH_SCORE",
        user=_current_user(request),
        target_type="batch",
        target_id=str(getattr(upload, "filename", "batch.csv")),
        details=f"Scored {summary['total']} rows (HIGH={summary['high']}, MED={summary['medium']}, LOW={summary['low']}, persisted={persisted_count})",
        ip_address=_client_ip(request),
    )
    return JSONResponse(
        {
            "summary": summary,
            "rows": results_rows,
            "csv_content": csv_buf.getvalue(),
        }
    )


async def batch_report_pdf(request: Request) -> Response:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    summary = payload.get("summary") or {}
    rows = payload.get("rows") or []
    pdf_bytes = build_batch_pdf(summary, rows)
    log_audit(
        "EXPORT_PDF",
        user=_current_user(request),
        target_type="report",
        target_id="batch_pdf",
        details=f"Exported batch PDF report for {len(rows)} rows.",
        ip_address=_client_ip(request),
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="fraudshield_batch_report.pdf"'},
    )


# ---------------------------------------------------------------------------
# Admin Authentication, Users & Audit Logs Endpoints
# ---------------------------------------------------------------------------
async def auth_me(request: Request) -> JSONResponse:
    user = _current_user(request)
    return JSONResponse({"authenticated": user is not None, "user": user})


async def auth_login(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    username = str(payload.get("username") or "").strip()
    password = str(payload.get("password") or "")
    user, token = authenticate_user(username, password)
    if user is None or token is None:
        log_audit(
            "LOGIN_FAILED",
            user={"username": username or "unknown", "role": "guest"},
            target_type="auth",
            target_id=username or "unknown",
            details="Invalid username or password.",
            ip_address=_client_ip(request),
        )
        return JSONResponse({"error": "Invalid username or password."}, status_code=401)

    log_audit(
        "LOGIN_SUCCESS",
        user=user,
        target_type="auth",
        target_id=user["username"],
        details=f"Signed in as {user['role']}.",
        ip_address=_client_ip(request),
    )
    is_https = bool(
        os.environ.get("RENDER")
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
        or request.url.scheme == "https"
    )
    resp = JSONResponse({"authenticated": True, "user": user})
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=is_https,
        samesite="lax",
        max_age=SESSION_TTL_HOURS * 3600,
        path="/",
    )
    return resp


async def auth_logout(request: Request) -> JSONResponse:
    user = _current_user(request)
    token = _extract_token(request)
    revoke_session(token)
    if user is not None:
        log_audit(
            "LOGOUT",
            user=user,
            target_type="auth",
            target_id=user["username"],
            details="Signed out.",
            ip_address=_client_ip(request),
        )
    resp = JSONResponse({"authenticated": False})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


async def auth_change_password(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=False)
    if err is not None:
        return err
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    try:
        ok = change_password(
            int(user["id"]),
            str(payload.get("current_password") or ""),
            str(payload.get("new_password") or ""),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not ok:
        return JSONResponse({"error": "User not found."}, status_code=404)
    log_audit(
        "CHANGE_PASSWORD",
        user=user,
        target_type="user",
        target_id=user["username"],
        details="Password updated successfully.",
        ip_address=_client_ip(request),
    )
    return JSONResponse({"status": "updated"})


async def admin_list_users(request: Request) -> JSONResponse:
    _user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    return JSONResponse({"users": list_users()})


async def admin_create_user(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
    try:
        created = create_user(
            str(payload.get("username") or ""),
            str(payload.get("password") or ""),
            display_name=str(payload.get("display_name") or ""),
            role=str(payload.get("role") or "analyst"),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    log_audit(
        "CREATE_USER",
        user=user,
        target_type="user",
        target_id=created["username"],
        details=f"Created user with role '{created['role']}'.",
        ip_address=_client_ip(request),
    )
    return JSONResponse({"user": created, "users": list_users()}, status_code=201)


async def admin_delete_user(request: Request) -> JSONResponse:
    user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    user_id = int(request.path_params.get("user_id", 0))
    if user_id == int(user["id"]):
        return JSONResponse({"error": "You cannot delete your own active account."}, status_code=400)
    try:
        ok, uname = delete_user(user_id)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not ok:
        return JSONResponse({"error": uname}, status_code=404)
    log_audit(
        "DELETE_USER",
        user=user,
        target_type="user",
        target_id=uname,
        details=f"Deleted user account '{uname}'.",
        ip_address=_client_ip(request),
    )
    return JSONResponse({"deleted": uname, "users": list_users()})


async def audit_logs_list(request: Request) -> JSONResponse:
    _user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    search = request.query_params.get("search", "")
    action = request.query_params.get("action", "ALL")
    limit = int(_to_float(request.query_params.get("limit", 250), 250))
    return JSONResponse(
        {
            "logs": list_audit_logs(search=search, action=action, limit=limit),
            "actions": get_audit_actions(),
        }
    )


async def audit_logs_export(request: Request) -> Response:
    user, err = _require_auth(request, admin_only=True)
    if err is not None:
        return err
    search = request.query_params.get("search", "")
    action = request.query_params.get("action", "ALL")
    csv_text = export_audit_logs_csv(search=search, action=action)
    log_audit(
        "EXPORT_AUDIT_CSV",
        user=user,
        target_type="report",
        target_id="audit_logs_csv",
        details=f"action={action}, search={search}",
        ip_address=_client_ip(request),
    )
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="fraudshield_audit_logs.csv"'},
    )


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/analytics", analytics, methods=["GET"]),
    Route("/api/metrics", metrics, methods=["GET"]),
    Route("/api/evaluate", evaluate_dataset, methods=["POST"]),
    Route("/api/reload", reload_models, methods=["POST"]),
    Route("/api/analyze", analyze, methods=["POST"]),
    # On-demand single transaction report exports
    Route("/api/report/transaction.pdf", report_transaction_pdf, methods=["POST"]),
    Route("/api/report/transaction.csv", report_transaction_csv, methods=["POST"]),
    # Alerts & history
    Route("/api/alerts", alerts_list, methods=["GET"]),
    Route("/api/alerts", alerts_clear, methods=["DELETE"]),
    Route("/api/alerts/export", alerts_export, methods=["GET"]),
    Route("/api/alerts/report.pdf", alerts_export_pdf, methods=["GET"]),
    Route("/api/alerts/{tx_id:str}/report.pdf", alert_report_pdf, methods=["GET"]),
    Route("/api/alerts/{tx_id:str}/report.csv", alert_report_csv, methods=["GET"]),
    Route("/api/alerts/{tx_id:str}", alerts_get, methods=["GET"]),
    Route("/api/alerts/{tx_id:str}", alerts_update, methods=["PATCH"]),
    Route("/api/alerts/{tx_id:str}", alerts_delete_one, methods=["DELETE"]),
    # Batch CSV & PDF
    Route("/api/batch/sample", batch_sample, methods=["GET"]),
    Route("/api/batch", batch_score, methods=["POST"]),
    Route("/api/batch/report.pdf", batch_report_pdf, methods=["POST"]),
    # Auth, Users & Audit Logs
    Route("/api/auth/me", auth_me, methods=["GET"]),
    Route("/api/auth/login", auth_login, methods=["POST"]),
    Route("/api/auth/logout", auth_logout, methods=["POST"]),
    Route("/api/auth/change-password", auth_change_password, methods=["POST"]),
    Route("/api/admin/users", admin_list_users, methods=["GET"]),
    Route("/api/admin/users", admin_create_user, methods=["POST"]),
    Route("/api/admin/users/{user_id:int}", admin_delete_user, methods=["DELETE"]),
    Route("/api/audit-logs", audit_logs_list, methods=["GET"]),
    Route("/api/audit-logs/export", audit_logs_export, methods=["GET"]),
    # Static plots & frontend
    Route("/api/artifacts/{filename:str}", artifact_plot, methods=["GET"]),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

@contextlib.asynccontextmanager
async def _lifespan(_app: Starlette):
    """Initialize SQLite schema & pre-load read-only model artifacts with flushed logs."""
    t0 = time.perf_counter()
    print("[startup] Initializing SQLite alerts DB...", flush=True)
    init_db()
    print("[startup] Initializing auth & audit DB...", flush=True)
    init_auth_db()
    print("[startup] Loading ML artifacts read-only...", flush=True)
    bundle = _load_bundle()
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[startup] Ready (is_ready={bundle.is_ready}) in {elapsed}s", flush=True)
    yield


app = Starlette(debug=False, routes=routes, lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("RENDER") else "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting FraudShield AI at http://{host}:{port}")
    if not os.environ.get("RENDER"):
        print(f"Default admin account: {DEFAULT_ADMIN_USERNAME} / {DEFAULT_ADMIN_PASSWORD}")
    uvicorn.run(app, host=host, port=port, log_level="info")
