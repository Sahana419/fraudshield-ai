"""SHAP and LIME Explainable AI (XAI) helpers with graceful fallbacks."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd

from src.utils import extract_native_booster, predict_fraud_proba

COLOR_RISK_UP = "#dc2626"    # Red: pushes prediction toward Fraud
COLOR_RISK_DOWN = "#0d9488"  # Teal: pushes prediction toward Legitimate

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "step": "Time Step (Hour)",
    "amount": "Transaction Amount",
    "oldbalanceOrg": "Origin Old Balance",
    "newbalanceOrig": "Origin New Balance",
    "oldbalanceDest": "Destination Old Balance",
    "newbalanceDest": "Destination New Balance",
    "type_CASH_OUT": "Type: CASH_OUT",
    "type_DEBIT": "Type: DEBIT",
    "type_PAYMENT": "Type: PAYMENT",
    "type_TRANSFER": "Type: TRANSFER",
    "type_CASH_IN": "Type: CASH_IN",
}


def build_plain_english_reasons(
    contributions: Sequence[Mapping[str, Any]],
    raw_record: Mapping[str, Any] | None = None,
    risk: Mapping[str, Any] | None = None,
    max_reasons: int = 4,
) -> list[str]:
    """Translate top feature contributions and balance checks into clear English."""
    tx = dict(raw_record or {})
    tier = str((risk or {}).get("tier", "")).upper()
    reasons: list[str] = []

    amount = float(tx.get("amount", 0.0) or 0.0)
    old_org = float(tx.get("oldbalanceOrg", 0.0) or 0.0)
    new_org = float(tx.get("newbalanceOrig", 0.0) or 0.0)
    old_dst = float(tx.get("oldbalanceDest", 0.0) or 0.0)
    new_dst = float(tx.get("newbalanceDest", 0.0) or 0.0)
    tx_type = str(tx.get("type", "")).upper()

    # High-signal domain checks grounded in PaySim fraud patterns.
    if amount > 0 and old_org > 0 and new_org == 0.0 and abs(old_org - amount) <= max(1.0, 0.01 * amount):
        reasons.append(
            f"Full account drain detected: origin balance drops from ${old_org:,.2f} to $0.00 matching the ${amount:,.2f} amount."
        )
    if tx_type in {"TRANSFER", "CASH_OUT"} and amount > 0 and old_dst == 0.0 and new_dst == 0.0:
        reasons.append(
            f"Unusual {tx_type} destination pattern: recipient balance stayed at $0.00 before and after a ${amount:,.2f} movement."
        )

    for item in contributions:
        if len(reasons) >= max_reasons:
            break
        feat = str(item.get("feature", ""))
        contrib = float(item.get("contribution", 0.0) or 0.0)
        if abs(contrib) < 1e-4:
            continue
        pretty = FEATURE_DISPLAY_NAMES.get(feat, feat)
        impact = "increased" if contrib >= 0 else "reduced"
        if feat.startswith("type_"):
            raw_val = item.get("raw_value", item.get("value", 0.0))
            if float(raw_val or 0.0) >= 0.5:
                reasons.append(f"Transaction type {pretty.replace('Type: ', '')} {impact} fraud risk ({contrib:+.3f}).")
            elif contrib < 0:
                reasons.append(f"Not being a {pretty.replace('Type: ', '')} transaction {impact} fraud risk ({contrib:+.3f}).")
        else:
            raw_val = item.get("raw_value")
            val_note = f" (${float(raw_val):,.2f})" if raw_val is not None and "balance" in feat.lower() or (raw_val is not None and feat == "amount") else (
                f" ({float(raw_val):.0f})" if raw_val is not None and feat == "step" else ""
            )
            reasons.append(f"{pretty}{val_note} {impact} fraud risk (impact: {contrib:+.3f}).")

    if not reasons:
        if tier == "LOW":
            reasons.append("Transaction attributes closely resemble legitimate historical payments.")
        else:
            reasons.append("Combined transaction features pushed the model's fraud score above baseline.")

    return reasons[:max_reasons]


def _as_row_df(
    X_scaled_row: pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """Normalize a single scaled instance into a 1-row DataFrame."""
    cols = [str(c) for c in feature_names]
    if isinstance(X_scaled_row, pd.DataFrame):
        row = X_scaled_row.iloc[[0]].copy()
        row.columns = [str(c) for c in row.columns]
        return row.reindex(columns=cols, fill_value=0.0).astype(float)
    if isinstance(X_scaled_row, pd.Series):
        return pd.DataFrame([X_scaled_row.to_dict()]).reindex(columns=cols, fill_value=0.0).astype(float)

    arr = np.asarray(X_scaled_row, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr[0].reshape(1, -1)
    if arr.shape[1] != len(cols):
        raise ValueError(
            f"Input feature count ({arr.shape[1]}) does not match feature_names ({len(cols)})."
        )
    return pd.DataFrame(arr[:1], columns=cols, dtype=float)


def _as_background_df(
    background_df: pd.DataFrame | np.ndarray | None,
    feature_names: Sequence[str],
    row_df: pd.DataFrame,
    max_rows: int = 200,
) -> tuple[pd.DataFrame, bool]:
    """Return a clean background DataFrame and a flag indicating if it was synthesized."""
    cols = [str(c) for c in feature_names]
    if background_df is not None:
        if isinstance(background_df, pd.DataFrame) and not background_df.empty:
            bg = background_df.copy()
            bg.columns = [str(c) for c in bg.columns]
            bg = bg.reindex(columns=cols, fill_value=0.0)
            bg = bg.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
            if len(bg) > max_rows:
                bg = bg.sample(n=max_rows, random_state=42)
            return bg.reset_index(drop=True), False
        elif not isinstance(background_df, pd.DataFrame):
            arr = np.asarray(background_df, dtype=float)
            if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == len(cols):
                bg = pd.DataFrame(arr, columns=cols).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                if len(bg) > max_rows:
                    bg = bg.sample(n=max_rows, random_state=42)
                return bg.reset_index(drop=True), False

    # Synthesize a small Gaussian neighborhood around the input row as a fallback.
    rng = np.random.default_rng(42)
    base = row_df.to_numpy(dtype=float)
    synth = np.repeat(base, repeats=50, axis=0) + rng.normal(loc=0.0, scale=0.5, size=(50, len(cols)))
    return pd.DataFrame(synth, columns=cols, dtype=float), True


def _extract_raw_lookup(
    raw_values: Mapping[str, Any] | pd.Series | pd.DataFrame | None,
) -> dict[str, float]:
    """Extract optional unscaled feature values for display alongside contributions."""
    if raw_values is None:
        return {}
    if isinstance(raw_values, pd.DataFrame):
        if raw_values.empty:
            return {}
        data = raw_values.iloc[0].to_dict()
    elif isinstance(raw_values, pd.Series):
        data = raw_values.to_dict()
    elif isinstance(raw_values, Mapping):
        data = dict(raw_values)
    else:
        return {}

    lookup: dict[str, float] = {}
    for k, v in data.items():
        try:
            lookup[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return lookup


def _build_contributions_payload(
    feature_names: Sequence[str],
    scaled_values: np.ndarray,
    contributions: np.ndarray,
    top_k: int = 10,
    raw_lookup: Mapping[str, float] | None = None,
    rules: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Sort feature contributions by absolute magnitude and take the top ``k``."""
    raw_lookup = raw_lookup or {}
    rules = rules or {}
    records: list[dict[str, Any]] = []

    for idx, feat in enumerate(feature_names):
        contrib = float(contributions[idx])
        scaled_val = float(scaled_values[idx])
        direction = "Increases Fraud Risk" if contrib >= 0 else "Decreases Fraud Risk"
        entry: dict[str, Any] = {
            "feature": str(feat),
            "value": round(scaled_val, 4),
            "contribution": round(contrib, 6),
            "direction": direction,
        }
        if str(feat) in raw_lookup:
            entry["raw_value"] = round(float(raw_lookup[str(feat)]), 4)
        if str(feat) in rules:
            entry["rule"] = rules[str(feat)]
        records.append(entry)

    records.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    top_records = records[: max(1, int(top_k))]
    return top_records, pd.DataFrame(top_records)


def _plot_contributions_bar(
    contrib_df: pd.DataFrame,
    title: str,
    xlabel: str,
) -> Any | None:
    """Create a horizontal diverging bar chart of top feature contributions."""
    if contrib_df is None or contrib_df.empty:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    plot_df = contrib_df.copy().iloc[::-1]  # Largest impact at top.
    labels = plot_df["feature"].astype(str).tolist()
    values = plot_df["contribution"].to_numpy(dtype=float)
    colors = [COLOR_RISK_UP if v >= 0 else COLOR_RISK_DOWN for v in values]

    fig_height = max(3.4, 0.42 * len(labels) + 1.2)
    fig, ax = plt.subplots(figsize=(6.8, fig_height))
    bars = ax.barh(labels, values, color=colors, edgecolor="none", height=0.65)
    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--", alpha=0.8)

    max_abs = float(np.max(np.abs(values))) if len(values) else 1.0
    pad = max_abs * 0.04 if max_abs > 0 else 0.01
    for bar, val in zip(bars, values):
        ha = "left" if val >= 0 else "right"
        offset = pad if val >= 0 else -pad
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            color="#1e293b",
        )

    ax.set_xlim(-(max_abs * 1.28 + 1e-6), max_abs * 1.28 + 1e-6)
    ax.set_xlabel(xlabel, fontsize=9.5, color="#334155")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _extract_positive_shap_vector(shap_values: Any, n_features: int) -> np.ndarray:
    """Extract the 1-D fraud-class SHAP contribution vector across SHAP versions."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=float)
    elif hasattr(shap_values, "values"):
        arr = np.asarray(shap_values.values, dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)

    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes)
        class_idx = 1 if arr.shape[2] > 1 else 0
        vec = arr[0, :, class_idx]
    elif arr.ndim == 2:
        vec = arr[0, :]
    else:
        vec = arr.ravel()

    if len(vec) != n_features:
        raise ValueError(f"Unexpected SHAP output shape {arr.shape} for {n_features} features.")
    return vec


def _extract_positive_base_value(expected_value: Any) -> float | None:
    """Normalize SHAP ``expected_value`` to a Python float for the fraud class."""
    if expected_value is None:
        return None
    try:
        arr = np.asarray(expected_value, dtype=float).ravel()
        if arr.size == 0:
            return None
        return float(arr[1] if arr.size > 1 else arr[0])
    except Exception:
        return None


def _is_tree_model(model: Any) -> bool:
    """Heuristic check for tree-based classifiers supported by TreeExplainer."""
    cls_name = type(model).__name__.lower()
    module_name = type(model).__module__.lower()
    tree_tokens = ("forest", "tree", "xgb", "lgbm", "lightgbm", "catboost", "gradientboost")
    return any(tok in cls_name or tok in module_name for tok in tree_tokens)


def _fallback_feature_attribution(
    model: Any,
    row_df: pd.DataFrame,
    feature_names: Sequence[str],
    top_k: int,
    raw_lookup: Mapping[str, float],
    warning_msg: str,
    method: str,
) -> dict[str, Any]:
    """Provide a transparent approximate fallback when SHAP/LIME is unavailable."""
    vals = row_df.to_numpy(dtype=float)[0]
    contrib: np.ndarray | None = None
    explainer_type = "Unavailable"
    xlabel = "Approximate Contribution"

    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_, dtype=float)
        if coefs.ndim == 2:
            coefs = coefs[0]
        if coefs.shape[0] == len(feature_names):
            contrib = coefs * vals
            explainer_type = "LinearCoefFallback"
            xlabel = "coef × scaled_value (fallback)"
    elif hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float).ravel()
        if importances.shape[0] == len(feature_names):
            # Signed lightly by local perturbation so users see directionality.
            contrib = np.zeros(len(feature_names), dtype=float)
            base_prob = float(predict_fraud_proba(model, row_df)[0])
            for idx in range(len(feature_names)):
                perturbed = row_df.copy()
                perturbed.iloc[0, idx] = 0.0
                zero_prob = float(predict_fraud_proba(model, perturbed)[0])
                delta = base_prob - zero_prob
                contrib[idx] = delta if abs(delta) > 1e-9 else importances[idx] * 0.0
            explainer_type = "SensitivityFallback"
            xlabel = "Δ fraud prob vs baseline (fallback)"

    if contrib is None:
        # Model-agnostic one-feature-at-a-time zero ablation fallback.
        try:
            base_prob = float(predict_fraud_proba(model, row_df)[0])
            contrib = np.zeros(len(feature_names), dtype=float)
            for idx in range(len(feature_names)):
                perturbed = row_df.copy()
                perturbed.iloc[0, idx] = 0.0
                contrib[idx] = base_prob - float(predict_fraud_proba(model, perturbed)[0])
            explainer_type = "AblationFallback"
            xlabel = "Δ fraud prob vs baseline (fallback)"
        except Exception:
            return {
                "method": method,
                "explainer_type": "Unavailable",
                "base_value": None,
                "contributions": [],
                "df": pd.DataFrame(),
                "figure": None,
                "warning": warning_msg,
                "success": False,
            }

    top_records, contrib_df = _build_contributions_payload(
        feature_names=feature_names,
        scaled_values=vals,
        contributions=contrib,
        top_k=top_k,
        raw_lookup=raw_lookup,
    )
    fig = _plot_contributions_bar(
        contrib_df,
        title=f"{method} Fallback Attribution ({explainer_type})",
        xlabel=xlabel,
    )
    return {
        "method": method,
        "explainer_type": explainer_type,
        "base_value": None,
        "contributions": top_records,
        "df": contrib_df,
        "figure": fig,
        "warning": f"{warning_msg} Showing {explainer_type} approximation instead.",
        "success": True,
    }


def explain_with_shap(
    model: Any,
    X_scaled_row: pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
    feature_names: Sequence[str],
    background_df: pd.DataFrame | np.ndarray | None = None,
    top_k: int = 10,
    raw_values: Mapping[str, Any] | pd.Series | pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute local SHAP feature contributions for one scaled PaySim transaction.

    Tries ``TreeExplainer`` for tree models, ``LinearExplainer`` for linear models,
    and falls back to ``KernelExplainer`` (or lightweight perturbation attribution
    if ``shap`` is unavailable or incompatible with the model).
    """
    cols = [str(c) for c in feature_names]
    row_df = _as_row_df(X_scaled_row, cols)
    raw_lookup = _extract_raw_lookup(raw_values)
    bg_df, bg_synthetic = _as_background_df(background_df, cols, row_df, max_rows=100)

    warning_parts: list[str] = []
    errors: list[str] = []
    shap_vec: np.ndarray | None = None
    base_value: float | None = None
    explainer_type = ""

    # 0. Exact native LightGBM TreeSHAP (works without importing shap/scipy DLLs).
    lgb_booster = extract_native_booster(model)
    if lgb_booster is not None:
        try:
            row_arr = row_df.to_numpy(dtype=float)
            contrib_raw = np.asarray(lgb_booster.predict(row_arr, pred_contrib=True), dtype=float)
            if contrib_raw.ndim == 2 and contrib_raw.shape[1] == len(cols) + 1:
                shap_vec = contrib_raw[0, :-1]
                base_value = float(contrib_raw[0, -1])
                explainer_type = "LightGBM Native TreeSHAP"
            elif contrib_raw.ndim == 2 and contrib_raw.shape[1] == len(cols):
                shap_vec = contrib_raw[0, :]
                base_value = None
                explainer_type = "LightGBM Native TreeSHAP"
            else:
                errors.append(f"Native TreeSHAP returned unexpected shape {contrib_raw.shape}")
        except Exception as exc:
            errors.append(f"LightGBM Native TreeSHAP failed: {exc}")

    # 1. If native booster didn't handle it, try the ``shap`` library.
    if shap_vec is None:
        if bg_synthetic:
            warning_parts.append(
                "background_sample.csv is missing or empty; using a synthetic local baseline."
            )

        try:
            import shap  # Lazy import avoids crashing when DLLs are blocked.
        except Exception as exc:
            return _fallback_feature_attribution(
                model=model,
                row_df=row_df,
                feature_names=cols,
                top_k=top_k,
                raw_lookup=raw_lookup,
                warning_msg=(
                    f"SHAP could not be imported ({exc})."
                    + (f" ({'; '.join(errors)})" if errors else "")
                ),
                method="SHAP",
            )

        # 1a. TreeExplainer for tree-based models.
        if _is_tree_model(model):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    explainer = shap.TreeExplainer(lgb_booster if lgb_booster is not None else model)
                    raw_shap = explainer.shap_values(row_df)
                shap_vec = _extract_positive_shap_vector(raw_shap, len(cols))
                base_value = _extract_positive_base_value(getattr(explainer, "expected_value", None))
                explainer_type = "TreeExplainer"
            except Exception as exc:
                errors.append(f"TreeExplainer failed: {exc}")

        # 1b. LinearExplainer for linear models (e.g., LogisticRegression).
        if shap_vec is None and hasattr(model, "coef_"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    explainer = shap.LinearExplainer(model, bg_df)
                    raw_shap = explainer.shap_values(row_df)
                shap_vec = _extract_positive_shap_vector(raw_shap, len(cols))
                base_value = _extract_positive_base_value(getattr(explainer, "expected_value", None))
                explainer_type = "LinearExplainer"
            except Exception as exc:
                errors.append(f"LinearExplainer failed: {exc}")

        # 1c. KernelExplainer fallback for arbitrary predict_proba wrappers.
        if shap_vec is None:
            try:
                bg_small = bg_df.sample(n=min(50, len(bg_df)), random_state=42)

                def _predict_fn(data: np.ndarray) -> np.ndarray:
                    df_in = pd.DataFrame(data, columns=cols)
                    return predict_fraud_proba(model, df_in)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    explainer = shap.KernelExplainer(_predict_fn, bg_small)
                    raw_shap = explainer.shap_values(row_df, nsamples=100, silent=True)
                shap_vec = _extract_positive_shap_vector(raw_shap, len(cols))
                base_value = _extract_positive_base_value(getattr(explainer, "expected_value", None))
                explainer_type = "KernelExplainer"
            except Exception as exc:
                errors.append(f"KernelExplainer failed: {exc}")

    if shap_vec is None:
        return _fallback_feature_attribution(
            model=model,
            row_df=row_df,
            feature_names=cols,
            top_k=top_k,
            raw_lookup=raw_lookup,
            warning_msg="All SHAP explainers failed (" + "; ".join(errors) + ").",
            method="SHAP",
        )

    top_records, contrib_df = _build_contributions_payload(
        feature_names=cols,
        scaled_values=row_df.to_numpy(dtype=float)[0],
        contributions=shap_vec,
        top_k=top_k,
        raw_lookup=raw_lookup,
    )
    fig = _plot_contributions_bar(
        contrib_df,
        title=f"SHAP Top Feature Contributions ({explainer_type})",
        xlabel="SHAP Contribution (+ Fraud Risk / − Legitimate)",
    )
    if errors and explainer_type != "LightGBM Native TreeSHAP":
        warning_parts.append(f"Used {explainer_type} fallback ({'; '.join(errors)}).")

    return {
        "method": "SHAP",
        "explainer_type": explainer_type,
        "base_value": base_value,
        "contributions": top_records,
        "df": contrib_df,
        "figure": fig,
        "warning": " ".join(warning_parts) if warning_parts else None,
        "success": True,
    }


def explain_with_lime(
    model: Any,
    X_scaled_row: pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
    feature_names: Sequence[str],
    background_df: pd.DataFrame | np.ndarray | None = None,
    top_k: int = 10,
    raw_values: Mapping[str, Any] | pd.Series | pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute local LIME feature weights for one scaled PaySim transaction."""
    cols = [str(c) for c in feature_names]
    row_df = _as_row_df(X_scaled_row, cols)
    raw_lookup = _extract_raw_lookup(raw_values)
    bg_df, bg_synthetic = _as_background_df(background_df, cols, row_df, max_rows=500)

    warning_parts: list[str] = []
    if bg_synthetic:
        warning_parts.append(
            "background_sample.csv is missing or empty; using a synthetic baseline for LIME."
        )

    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as exc:
        return _fallback_feature_attribution(
            model=model,
            row_df=row_df,
            feature_names=cols,
            top_k=top_k,
            raw_lookup=raw_lookup,
            warning_msg=f"LIME could not be imported ({exc}).",
            method="LIME",
        )

    def _predict_proba_2d(data: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(data, columns=cols)
        pos_probs = predict_fraud_proba(model, df_in)
        return np.column_stack([1.0 - pos_probs, pos_probs])

    try:
        explainer = LimeTabularExplainer(
            training_data=bg_df.to_numpy(dtype=float),
            feature_names=cols,
            class_names=["Legitimate", "Fraud"],
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )
        exp = explainer.explain_instance(
            data_row=row_df.to_numpy(dtype=float)[0],
            predict_fn=_predict_proba_2d,
            num_features=min(max(1, int(top_k)), len(cols)),
            labels=(1,),
        )

        # Map feature index -> LIME weight and condition string.
        exp_map = exp.as_map()
        label_key = 1 if 1 in exp_map else next(iter(exp_map.keys()))
        index_weights = exp_map[label_key]
        label_rules = exp.as_list(label=label_key)

        contrib_vec = np.zeros(len(cols), dtype=float)
        rule_map: dict[str, str] = {}
        for idx_pair, rule_pair in zip(index_weights, label_rules):
            feat_idx, weight = idx_pair
            rule_text, _ = rule_pair
            contrib_vec[int(feat_idx)] = float(weight)
            rule_map[cols[int(feat_idx)]] = str(rule_text)

        # If more pairs existed in exp_map than exp_list, preserve weights safely.
        for feat_idx, weight in index_weights:
            contrib_vec[int(feat_idx)] = float(weight)

        # Keep only features returned by LIME (top_k).
        top_records, contrib_df = _build_contributions_payload(
            feature_names=cols,
            scaled_values=row_df.to_numpy(dtype=float)[0],
            contributions=contrib_vec,
            top_k=min(max(1, int(top_k)), len(index_weights)),
            raw_lookup=raw_lookup,
            rules=rule_map,
        )
        fig = _plot_contributions_bar(
            contrib_df,
            title="LIME Local Surrogate Feature Weights",
            xlabel="LIME Weight (+ Fraud Risk / − Legitimate)",
        )
        return {
            "method": "LIME",
            "explainer_type": "LimeTabularExplainer",
            "base_value": float(exp.intercept.get(label_key, 0.0))
            if isinstance(getattr(exp, "intercept", None), dict)
            else None,
            "contributions": top_records,
            "df": contrib_df,
            "figure": fig,
            "warning": " ".join(warning_parts) if warning_parts else None,
            "success": True,
        }
    except Exception as exc:
        return _fallback_feature_attribution(
            model=model,
            row_df=row_df,
            feature_names=cols,
            top_k=top_k,
            raw_lookup=raw_lookup,
            warning_msg=f"LIME explanation failed ({exc}).",
            method="LIME",
        )
