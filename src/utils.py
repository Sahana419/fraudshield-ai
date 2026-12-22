"""Path helpers, safe artifact loading, and feature preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import pickle

import numpy as np
import pandas as pd

# Project paths resolved relative to this file so imports work from any CWD.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_DATA_PATH: Path = DATA_DIR / "transactions.csv"

# PaySim schema constants.
NUMERIC_FEATURES: list[str] = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
CATEGORICAL_FEATURE: str = "type"
TARGET_COL: str = "isFraud"
INPUT_COLUMNS: list[str] = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
TRANSACTION_TYPES: list[str] = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

REQUIRED_ARTIFACTS: list[str] = [
    "best_model.pkl",
    "scaler.pkl",
    "feature_names.pkl",
]
OPTIONAL_ARTIFACTS: list[str] = [
    "metrics.csv",
    "background_sample.csv",
    "confusion_matrix.png",
    "pr_curve.png",
]
ALL_EXPECTED_ARTIFACTS: list[str] = REQUIRED_ARTIFACTS + OPTIONAL_ARTIFACTS


@dataclass
class ArtifactsBundle:
    """Container for pre-trained model artifacts and their load status."""

    models_dir: Path
    data_path: Path
    model: Any = None
    scaler: Any = None
    feature_names: list[str] | None = None
    metrics_df: pd.DataFrame | None = None
    background_df: pd.DataFrame | None = None
    confusion_matrix_path: Path | None = None
    pr_curve_path: Path | None = None
    artifact_status: dict[str, bool] = field(default_factory=dict)
    missing_required: list[str] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)
    load_errors: dict[str, str] = field(default_factory=dict)
    dataset_exists: bool = False

    @property
    def is_ready(self) -> bool:
        """True when all required scoring artifacts loaded successfully."""
        return (
            self.model is not None
            and self.scaler is not None
            and bool(self.feature_names)
        )


def _safe_load_serialized(path: Path) -> Any:
    """Load a serialized artifact via joblib first, then stdlib pickle."""
    errors: list[str] = []
    try:
        import joblib  # Lazy import so environments without joblib degrade cleanly.

        return joblib.load(path)
    except Exception as exc:  # pragma: no cover - runtime safety net
        errors.append(f"joblib: {exc}")

    try:
        with path.open("rb") as fh:
            return pickle.load(fh)
    except Exception as exc:  # pragma: no cover - runtime safety net
        errors.append(f"pickle: {exc}")

    raise RuntimeError("; ".join(errors))


def load_artifacts(
    models_dir: Path | str | None = None,
    data_path: Path | str | None = None,
) -> ArtifactsBundle:
    """Safely load pre-trained artifacts without raising on missing/corrupt files.

    Returns an ``ArtifactsBundle`` with per-file status flags and error messages
    so the UI can display clear setup instructions instead of a traceback.
    """
    resolved_models_dir = Path(models_dir) if models_dir else MODELS_DIR
    resolved_data_path = Path(data_path) if data_path else DEFAULT_DATA_PATH

    bundle = ArtifactsBundle(
        models_dir=resolved_models_dir,
        data_path=resolved_data_path,
        dataset_exists=resolved_data_path.is_file(),
    )

    for filename in ALL_EXPECTED_ARTIFACTS:
        file_path = resolved_models_dir / filename
        exists = file_path.is_file()
        bundle.artifact_status[filename] = False

        if not exists:
            if filename in REQUIRED_ARTIFACTS:
                bundle.missing_required.append(filename)
            else:
                bundle.missing_optional.append(filename)
            continue

        try:
            if filename == "best_model.pkl":
                bundle.model = _safe_load_serialized(file_path)
            elif filename == "scaler.pkl":
                bundle.scaler = _safe_load_serialized(file_path)
            elif filename == "feature_names.pkl":
                loaded_names = _safe_load_serialized(file_path)
                bundle.feature_names = [str(col) for col in loaded_names]
            elif filename == "metrics.csv":
                bundle.metrics_df = pd.read_csv(file_path)
            elif filename == "background_sample.csv":
                bundle.background_df = pd.read_csv(file_path)
            elif filename == "confusion_matrix.png":
                bundle.confusion_matrix_path = file_path
            elif filename == "pr_curve.png":
                bundle.pr_curve_path = file_path

            bundle.artifact_status[filename] = True
        except Exception as exc:
            bundle.load_errors[filename] = str(exc)
            if filename in REQUIRED_ARTIFACTS:
                bundle.missing_required.append(filename)
            else:
                bundle.missing_optional.append(filename)

    return bundle


def coerce_records_to_df(
    raw_records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    """Convert a DataFrame, single dict, or sequence of dicts into a DataFrame."""
    if isinstance(raw_records, pd.DataFrame):
        df = raw_records.copy()
    elif isinstance(raw_records, Mapping):
        df = pd.DataFrame([dict(raw_records)])
    elif isinstance(raw_records, Sequence) and not isinstance(raw_records, (str, bytes)):
        df = pd.DataFrame([dict(item) for item in raw_records])
    else:
        raise TypeError(
            "raw_records must be a DataFrame, mapping, or sequence of mappings."
        )

    df.columns = [str(col).strip() for col in df.columns]
    return df


def validate_input_columns(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Check whether required PaySim feature columns are present in ``df``."""
    cleaned_cols = {str(col).strip() for col in df.columns}
    missing = [col for col in INPUT_COLUMNS if col not in cleaned_cols]
    return len(missing) == 0, missing


def align_features(
    raw_records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Clean raw PaySim records and align one-hot ``type`` columns to ``feature_names``."""
    if not feature_names:
        raise ValueError("feature_names must be a non-empty sequence of column names.")

    df = coerce_records_to_df(raw_records)
    if df.empty:
        return pd.DataFrame(columns=list(feature_names), dtype=float)

    original_index = df.index
    target_cols = [str(col) for col in feature_names]

    # Replace infinities before numeric coercion/imputation.
    df = df.replace([np.inf, -np.inf], np.nan)

    # Ensure numeric feature columns exist and are cleanly typed.
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    # Normalize transaction type and expand to dummy columns.
    if CATEGORICAL_FEATURE in df.columns:
        type_series = (
            df[CATEGORICAL_FEATURE]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .str.upper()
        )
    else:
        type_series = pd.Series("UNKNOWN", index=original_index)

    aligned = pd.DataFrame(index=original_index)
    for col in target_cols:
        if col in NUMERIC_FEATURES:
            aligned[col] = df[col].astype(float)
        elif col.startswith(f"{CATEGORICAL_FEATURE}_"):
            category = col[len(f"{CATEGORICAL_FEATURE}_") :].strip().upper()
            aligned[col] = (type_series == category).astype(float)
        elif col in df.columns:
            aligned[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        else:
            aligned[col] = 0.0

    aligned = aligned.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return aligned[target_cols].astype(float)


def prepare_input_df(
    raw_records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    scaler: Any | None = None,
) -> pd.DataFrame:
    """Align raw PaySim records to ``feature_names`` and scale with ``scaler``.

    Works cleanly with ``pd.get_dummies(drop_first=True)`` feature schemas: if the
    input ``type`` is the dropped reference category (e.g., ``CASH_IN``), all
    remaining ``type_*`` dummy columns remain ``0.0``.
    """
    aligned_df = align_features(raw_records, feature_names)
    if aligned_df.empty or scaler is None:
        return aligned_df

    target_cols = list(aligned_df.columns)
    try:
        scaled_array = scaler.transform(aligned_df)
    except Exception:
        # Fallback for scalers fitted on numpy arrays without feature names.
        scaled_array = scaler.transform(aligned_df.to_numpy(dtype=float))

    return pd.DataFrame(scaled_array, columns=target_cols, index=aligned_df.index)


def extract_native_booster(model: Any) -> Any | None:
    """Return a native LightGBM Booster if ``model`` is a LightGBM estimator/booster.

    On newer scikit-learn versions (e.g., 1.10+ on Python 3.15), older pickled
    ``LGBMClassifier`` wrappers can fail inside ``predict_proba`` with
    ``TypeError: 'NoneType' object is not callable`` (``_LGBMValidateData``).
    Using the underlying C++ ``Booster`` directly bypasses that wrapper cleanly.
    """
    if model is None:
        return None
    cls_name = type(model).__name__
    module_name = type(model).__module__.lower()
    if "lightgbm" in module_name and cls_name == "Booster":
        return model
    for attr in ("booster_", "_Booster"):
        try:
            candidate = getattr(model, attr, None)
        except Exception:
            candidate = None
        if candidate is not None and callable(getattr(candidate, "predict", None)):
            if "lightgbm" in type(candidate).__module__.lower() or type(candidate).__name__ == "Booster":
                return candidate
    return None


def get_model_metadata(bundle: ArtifactsBundle) -> dict[str, Any]:
    """Summarize loaded model metadata, saved artifact status, and best metrics."""
    model_name = type(bundle.model).__name__ if bundle.model is not None else "Unavailable"
    meta: dict[str, Any] = {
        "model_name": model_name,
        "model_version": f"{model_name}-v1.0" if bundle.model is not None else "N/A",
        "feature_count": len(bundle.feature_names or []),
        "feature_names": list(bundle.feature_names or []),
        "explainability": "LightGBM Native TreeSHAP (pred_contrib=True); LIME removed for Python 3.15 compatibility",
        "pr_auc": None,
        "roc_auc": None,
        "recall": None,
        "precision": None,
        "f1": None,
        "accuracy": None,
        "artifacts_present": [k for k, ok in bundle.artifact_status.items() if ok],
        "read_only_model": True,
    }
    df = bundle.metrics_df
    if df is not None and not df.empty and "PR_AUC" in df.columns:
        try:
            best_idx = int(pd.to_numeric(df["PR_AUC"], errors="coerce").idxmax())
            row = df.loc[best_idx]
            meta["model_name"] = str(row.get("Model", model_name))
            meta["model_version"] = f"{meta['model_name']}-v1.0"
            for src_col, key in [
                ("PR_AUC", "pr_auc"),
                ("ROC_AUC", "roc_auc"),
                ("Recall", "recall"),
                ("Precision", "precision"),
                ("F1", "f1"),
                ("Accuracy", "accuracy"),
            ]:
                if src_col in row and pd.notna(row[src_col]):
                    meta[key] = float(row[src_col])
        except Exception:
            pass
    return meta


def validate_transaction_inputs(
    payload: Mapping[str, Any],
) -> tuple[dict[str, float], list[dict[str, str]]]:
    """Validate raw PaySim numeric fields and return non-blocking warnings.

    Returns ``(sanitized_numbers, warnings)`` where ``sanitized_numbers`` has
    non-negative floats safe for model scoring and ``warnings`` lists clear
    human-readable sanity notices (negative values, origin balance mismatch,
    and missing/zero destination balances defaulted to ``0.00``).
    """
    warnings_list: list[dict[str, str]] = []
    sanitized: dict[str, float] = {}

    field_labels = {
        "amount": "Transaction Amount",
        "oldbalanceOrg": "Origin Old Balance",
        "newbalanceOrig": "Origin New Balance",
        "oldbalanceDest": "Destination Old Balance",
        "newbalanceDest": "Destination New Balance",
    }

    missing_dest_fields: list[str] = []
    for field, label in field_labels.items():
        raw_val = payload.get(field)
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            sanitized[field] = 0.0
            if field in ("oldbalanceDest", "newbalanceDest"):
                missing_dest_fields.append(label)
            continue
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            sanitized[field] = 0.0
            warnings_list.append(
                {
                    "code": "invalid_number",
                    "severity": "warning",
                    "field": field,
                    "message": f"{label} ('{raw_val}') is not a valid number; defaulted to $0.00.",
                }
            )
            continue

        if np.isnan(num) or np.isinf(num):
            sanitized[field] = 0.0
            warnings_list.append(
                {
                    "code": "non_finite",
                    "severity": "warning",
                    "field": field,
                    "message": f"{label} was non-finite; defaulted to $0.00.",
                }
            )
            continue

        if num < 0.0:
            sanitized[field] = 0.0
            warnings_list.append(
                {
                    "code": "negative_value",
                    "severity": "danger",
                    "field": field,
                    "message": f"{label} cannot be negative (received {num:,.2f}); scored using $0.00.",
                }
            )
        else:
            sanitized[field] = round(num, 2)

    if missing_dest_fields:
        warnings_list.append(
            {
                "code": "dest_defaulted",
                "severity": "info",
                "field": "destination",
                "message": f"{' and '.join(missing_dest_fields)} missing/blank — defaulted to $0.00.",
            }
        )

    tx_type = str(payload.get("type") or "TRANSFER").strip().upper()
    amount = sanitized["amount"]
    old_org = sanitized["oldbalanceOrg"]
    new_org = sanitized["newbalanceOrig"]
    old_dst = sanitized["oldbalanceDest"]
    new_dst = sanitized["newbalanceDest"]

    # Check origin balance arithmetic consistency (CASH_IN credits origin; others debit origin).
    expected_new_org = (old_org + amount) if tx_type == "CASH_IN" else max(0.0, old_org - amount)
    diff = abs(expected_new_org - new_org)
    tolerance = max(1.0, 0.01 * amount)
    if (amount > 0 or old_org > 0) and diff > tolerance:
        op_symbol = "+" if tx_type == "CASH_IN" else "−"
        warnings_list.append(
            {
                "code": "origin_balance_mismatch",
                "severity": "warning",
                "field": "newbalanceOrig",
                "message": (
                    f"Origin balance mismatch: {old_org:,.2f} {op_symbol} {amount:,.2f} = "
                    f"${expected_new_org:,.2f}, but Origin New Balance is ${new_org:,.2f} "
                    f"(diff ${diff:,.2f})."
                ),
            }
        )

    # Note zero destination balances for positive-value transactions (only if not already flagged missing).
    if amount > 0 and old_dst == 0.0 and new_dst == 0.0 and not missing_dest_fields:
        warnings_list.append(
            {
                "code": "zero_dest_balances",
                "severity": "info",
                "field": "destination",
                "message": (
                    "Destination Old & New Balance are both $0.00 "
                    "(normal for unknown/merchant accounts, but also seen in PaySim drain transfers)."
                ),
            }
        )

    return sanitized, warnings_list


def predict_fraud_proba(model: Any, X_scaled: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return 1-D array of positive-class (fraud) probabilities in ``[0, 1]``.

    Handles native LightGBM boosters (avoiding sklearn wrapper incompatibilities
    on Python 3.15), standard ``predict_proba`` estimators, ``decision_function``
    models, and guards cleanly against ``None`` models or empty inputs.
    """
    if model is None:
        raise ValueError("Model artifact is not loaded (None).")

    if isinstance(X_scaled, pd.DataFrame):
        if X_scaled.empty:
            return np.array([], dtype=float)
        arr = X_scaled.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        X_input: Any = X_scaled.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        arr = np.asarray(X_scaled, dtype=float)
        if arr.size == 0:
            return np.array([], dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        X_input = arr

    def _normalize_probs(raw: Any) -> np.ndarray:
        probs = np.asarray(raw, dtype=float)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            probs = probs[:, 1]
        else:
            probs = probs.ravel()
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(probs, 0.0, 1.0)

    # 1. Prefer native LightGBM Booster directly to avoid _LGBMValidateData=None errors.
    booster = extract_native_booster(model)
    if booster is not None:
        return _normalize_probs(booster.predict(arr))

    # 2. Standard scikit-learn / XGBoost predict_proba path.
    predict_proba_fn = getattr(model, "predict_proba", None)
    if callable(predict_proba_fn):
        try:
            return _normalize_probs(predict_proba_fn(X_input))
        except Exception:
            try:
                return _normalize_probs(predict_proba_fn(arr))
            except Exception as exc:
                # Fall through to decision_function / predict only if available.
                last_err = exc
    else:
        last_err = None

    decision_fn = getattr(model, "decision_function", None)
    if callable(decision_fn):
        scores = np.asarray(decision_fn(arr), dtype=float).ravel()
        scores = np.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0))), 0.0, 1.0)

    predict_fn = getattr(model, "predict", None)
    if callable(predict_fn):
        return _normalize_probs(predict_fn(arr))

    if last_err is not None:
        raise RuntimeError(f"Model prediction failed: {last_err}") from last_err
    raise TypeError(f"Loaded model ({type(model).__name__}) exposes no callable prediction method.")
