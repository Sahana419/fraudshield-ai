"""Streamlit dashboard for Digital Fraud Detection with Explainable AI (XAI)."""

from __future__ import annotations

import io
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st

# Ensure project root is importable regardless of the directory streamlit runs from.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import build_plain_english_reasons, explain_with_lime, explain_with_shap
from src.risk_engine import (
    TIER_BG_COLORS,
    TIER_COLORS,
    build_customer_guidance,
    evaluate_batch,
    evaluate_risk,
    validate_thresholds,
)
from src.utils import (
    ALL_EXPECTED_ARTIFACTS,
    INPUT_COLUMNS,
    REQUIRED_ARTIFACTS,
    TRANSACTION_TYPES,
    ArtifactsBundle,
    align_features,
    load_artifacts,
    predict_fraud_proba,
    prepare_input_df,
    validate_input_columns,
)

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Digital Fraud Detection & XAI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .risk-card {
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        margin-bottom: 0.75rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.30rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.90rem;
        letter-spacing: 0.04em;
    }
    .section-note {
        font-size: 0.92rem;
        color: #475569;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Illustrative PaySim preset transactions.
PRESETS: dict[str, dict[str, Any]] = {
    "fraud_transfer": {
        "label": "Fraud-like: Large Transfer Drain",
        "step": 1,
        "type": "TRANSFER",
        "amount": 181000.00,
        "oldbalanceOrg": 181000.00,
        "newbalanceOrig": 0.00,
        "oldbalanceDest": 0.00,
        "newbalanceDest": 0.00,
    },
    "fraud_cashout": {
        "label": "Fraud-like: Sudden Cash-Out",
        "step": 380,
        "type": "CASH_OUT",
        "amount": 950000.00,
        "oldbalanceOrg": 950000.00,
        "newbalanceOrig": 0.00,
        "oldbalanceDest": 21182.00,
        "newbalanceDest": 971182.00,
    },
    "normal_payment": {
        "label": "Normal: Routine Payment",
        "step": 45,
        "type": "PAYMENT",
        "amount": 420.50,
        "oldbalanceOrg": 12450.00,
        "newbalanceOrig": 12029.50,
        "oldbalanceDest": 0.00,
        "newbalanceDest": 0.00,
    },
}

DEFAULT_SAMPLE_ROWS = [
    PRESETS["normal_payment"],
    {
        "step": 120,
        "type": "CASH_IN",
        "amount": 3500.00,
        "oldbalanceOrg": 8200.00,
        "newbalanceOrig": 11700.00,
        "oldbalanceDest": 45000.00,
        "newbalanceDest": 41500.00,
    },
    {
        "step": 190,
        "type": "DEBIT",
        "amount": 850.00,
        "oldbalanceOrg": 5400.00,
        "newbalanceOrig": 4550.00,
        "oldbalanceDest": 19000.00,
        "newbalanceDest": 19850.00,
    },
    PRESETS["fraud_transfer"],
    PRESETS["fraud_cashout"],
]


def _init_form_state() -> None:
    """Seed Streamlit session state defaults for the single transaction form."""
    default = PRESETS["normal_payment"]
    defaults = {
        "tx_step": int(default["step"]),
        "tx_type": str(default["type"]),
        "tx_amount": float(default["amount"]),
        "tx_oldbalanceOrg": float(default["oldbalanceOrg"]),
        "tx_newbalanceOrig": float(default["newbalanceOrig"]),
        "tx_oldbalanceDest": float(default["oldbalanceDest"]),
        "tx_newbalanceDest": float(default["newbalanceDest"]),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_preset(preset_key: str) -> None:
    """Update form widgets with a selected preset example."""
    preset = PRESETS[preset_key]
    st.session_state["tx_step"] = int(preset["step"])
    st.session_state["tx_type"] = str(preset["type"])
    st.session_state["tx_amount"] = float(preset["amount"])
    st.session_state["tx_oldbalanceOrg"] = float(preset["oldbalanceOrg"])
    st.session_state["tx_newbalanceOrig"] = float(preset["newbalanceOrig"])
    st.session_state["tx_oldbalanceDest"] = float(preset["oldbalanceDest"])
    st.session_state["tx_newbalanceDest"] = float(preset["newbalanceDest"])


@st.cache_resource(show_spinner=False)
def _cached_load_artifacts(models_dir_str: str) -> ArtifactsBundle:
    """Cache loaded model artifacts for responsive UI interactions."""
    return load_artifacts(models_dir=models_dir_str)


def _close_mpl_figure(fig: Any) -> None:
    """Safely close a Matplotlib figure after rendering in Streamlit."""
    if fig is None:
        return
    try:
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception:
        pass


def _build_sample_csv_bytes() -> bytes:
    """Generate a small downloadable PaySim template CSV for batch testing."""
    rows = [{col: row[col] for col in INPUT_COLUMNS} for row in DEFAULT_SAMPLE_ROWS]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _render_missing_artifacts_notice(bundle: ArtifactsBundle) -> None:
    """Display friendly setup instructions when required model files are absent."""
    missing = ", ".join(f"`{name}`" for name in bundle.missing_required)
    st.warning(
        f"**Model artifacts are not ready yet.** Missing required files in `{bundle.models_dir}`: {missing}."
    )
    if bundle.load_errors:
        with st.expander("View artifact load error details"):
            for fname, err in bundle.load_errors.items():
                st.code(f"{fname}: {err}", language="text")

    st.info(
        "To activate live scoring and XAI explanations:\n"
        "1. Open Google Colab and upload `transactions.csv` to `/content/transactions.csv`.\n"
        "2. Paste/run `src/colab_train.py` (it compares Logistic Regression, Random Forest, XGBoost, and LightGBM).\n"
        "3. Download `/content/fraud_models.zip` and extract its contents into `fraud_detection_xai/models/`.\n"
        "4. Click **Reload Artifacts** in the sidebar."
    )


def _render_sidebar(bundle: ArtifactsBundle) -> tuple[float, float]:
    """Render sidebar threshold controls, artifact status, and Colab quickstart."""
    with st.sidebar:
        st.header("Risk Controls")
        low_threshold = st.slider(
            "Low Risk Threshold (APPROVE <)",
            min_value=0.05,
            max_value=0.90,
            value=0.30,
            step=0.05,
            help="Transactions with fraud probability below this value are approved automatically.",
        )
        high_threshold = st.slider(
            "High Risk Threshold (BLOCK ≥)",
            min_value=0.10,
            max_value=0.95,
            value=0.70,
            step=0.05,
            help="Transactions at or above this probability are blocked immediately.",
        )

        thresholds_valid = True
        try:
            low_threshold, high_threshold = validate_thresholds(low_threshold, high_threshold)
        except ValueError as exc:
            thresholds_valid = False
            st.error(str(exc))
            low_threshold, high_threshold = 0.30, 0.70
            st.caption("Temporarily using defaults: Low = 0.30, High = 0.70")

        if thresholds_valid:
            st.caption(
                f"LOW: `< {low_threshold:.0%}` · "
                f"MEDIUM: `{low_threshold:.0%}–{high_threshold:.0%}` · "
                f"HIGH: `≥ {high_threshold:.0%}`"
            )

        st.divider()
        st.header("Artifact Status")
        if bundle.is_ready:
            st.success("Ready for Scoring & XAI")
        else:
            st.warning("Awaiting Colab Artifacts")

        for filename in ALL_EXPECTED_ARTIFACTS:
            loaded = bundle.artifact_status.get(filename, False)
            kind = "req" if filename in REQUIRED_ARTIFACTS else "opt"
            icon = "✅" if loaded else ("❌" if kind == "req" else "⚪")
            st.markdown(f"{icon} `{filename}` *({kind})*")

        data_icon = "✅" if bundle.dataset_exists else "⚪"
        st.markdown(f"{data_icon} `data/transactions.csv` *(ref)*")

        if st.button("Reload Artifacts", use_container_width=True):
            _cached_load_artifacts.clear()
            st.rerun()

        st.divider()
        with st.expander("Colab Training Quickstart"):
            st.markdown(
                """
                1. Open [Google Colab](https://colab.research.google.com/).
                2. Install packages:
                   ```bash
                   pip install imbalanced-learn xgboost lightgbm shap lime joblib seaborn
                   ```
                3. Upload PaySim `transactions.csv` to `/content/transactions.csv`.
                4. Run `src/colab_train.py` in Colab.
                5. Download `/content/fraud_models.zip` and extract into `models/`.
                6. Click **Reload Artifacts** above.
                """
            )

    return low_threshold, high_threshold


def _render_model_comparison_tab(bundle: ArtifactsBundle) -> None:
    """Tab 1: Model metrics table, best PR_AUC highlight, and evaluation plots."""
    st.subheader("Model Comparison & Evaluation")
    st.markdown(
        "<p class='section-note'>Because PaySim is heavily imbalanced, model selection prioritizes "
        "<strong>PR-AUC (Average Precision)</strong> alongside Precision, Recall, F1, ROC-AUC, and Accuracy.</p>",
        unsafe_allow_html=True,
    )

    metrics_df = bundle.metrics_df
    if metrics_df is not None and not metrics_df.empty:
        display_df = metrics_df.copy()
        if "PR_AUC" in display_df.columns:
            display_df["PR_AUC"] = pd.to_numeric(display_df["PR_AUC"], errors="coerce")
            best_idx = int(display_df["PR_AUC"].idxmax())
            best_row = display_df.loc[best_idx]

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Best Model", str(best_row.get("Model", "N/A")))
            c2.metric("PR-AUC", f"{float(best_row.get('PR_AUC', 0.0)):.4f}")
            c3.metric("ROC-AUC", f"{float(best_row.get('ROC_AUC', 0.0)):.4f}")
            c4.metric("Recall", f"{float(best_row.get('Recall', 0.0)):.4f}")
            c5.metric("F1 Score", f"{float(best_row.get('F1', 0.0)):.4f}")

            st.markdown("#### Metrics Table *(best PR-AUC highlighted)*")

            def _highlight_best(row: pd.Series) -> list[str]:
                if row.name == best_idx:
                    return ["background-color: #dcfce7; font-weight: 700; color: #14532d;"] * len(row)
                return [""] * len(row)

            numeric_cols = [
                col
                for col in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
                if col in display_df.columns
            ]
            fmt_map = {col: "{:.4f}" for col in numeric_cols}
            if "Train_Time_Sec" in display_df.columns:
                fmt_map["Train_Time_Sec"] = "{:.2f}s"

            try:
                styled = display_df.style.apply(_highlight_best, axis=1).format(fmt_map)
                st.dataframe(styled, use_container_width=True, hide_index=True)
            except Exception:
                st.dataframe(display_df, use_container_width=True, hide_index=True)
        else:
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Compact metric comparison chart if expected columns exist.
        chart_metrics = [m for m in ["PR_AUC", "ROC_AUC", "F1", "Recall", "Precision"] if m in display_df.columns]
        if "Model" in display_df.columns and chart_metrics:
            with st.expander("Metric Comparison Chart", expanded=False):
                chart_df = display_df.set_index("Model")[chart_metrics]
                st.bar_chart(chart_df)
    else:
        st.info(
            "`models/metrics.csv` is not available yet. Run `src/colab_train.py` in Google Colab "
            "and place `metrics.csv` inside `models/` to view the comparison table."
        )

    st.divider()
    col_cm, col_pr = st.columns(2)
    with col_cm:
        st.markdown("#### Confusion Matrix (Best Model)")
        if bundle.confusion_matrix_path and bundle.confusion_matrix_path.is_file():
            st.image(str(bundle.confusion_matrix_path), use_container_width=True)
        else:
            st.info("`models/confusion_matrix.png` not found yet.")

    with col_pr:
        st.markdown("#### Precision–Recall Curve Comparison")
        if bundle.pr_curve_path and bundle.pr_curve_path.is_file():
            st.image(str(bundle.pr_curve_path), use_container_width=True)
        else:
            st.info("`models/pr_curve.png` not found yet.")


def _render_single_scorer_tab(
    bundle: ArtifactsBundle,
    low_threshold: float,
    high_threshold: float,
) -> None:
    """Tab 2: Single transaction scorer with risk engine output and SHAP/LIME XAI."""
    st.subheader("Single Transaction Scorer & Explainable AI")

    if not bundle.is_ready:
        _render_missing_artifacts_notice(bundle)
        return

    _init_form_state()

    st.markdown("**Load a preset example:**")
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        st.button(
            PRESETS["fraud_transfer"]["label"],
            on_click=_apply_preset,
            args=("fraud_transfer",),
            use_container_width=True,
        )
    with pcol2:
        st.button(
            PRESETS["fraud_cashout"]["label"],
            on_click=_apply_preset,
            args=("fraud_cashout",),
            use_container_width=True,
        )
    with pcol3:
        st.button(
            PRESETS["normal_payment"]["label"],
            on_click=_apply_preset,
            args=("normal_payment",),
            use_container_width=True,
        )

    with st.form("single_tx_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            step = st.number_input("step (hour)", min_value=0, max_value=10000, step=1, key="tx_step")
        with c2:
            tx_type = st.selectbox("type", options=TRANSACTION_TYPES, key="tx_type")
        with c3:
            amount = st.number_input("amount", min_value=0.0, step=100.0, format="%.2f", key="tx_amount")
        with c4:
            top_k = st.slider("Top XAI Features", min_value=3, max_value=12, value=8)

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            oldbalance_org = st.number_input(
                "oldbalanceOrg", min_value=0.0, step=100.0, format="%.2f", key="tx_oldbalanceOrg"
            )
        with b2:
            newbalance_orig = st.number_input(
                "newbalanceOrig", min_value=0.0, step=100.0, format="%.2f", key="tx_newbalanceOrig"
            )
        with b3:
            oldbalance_dest = st.number_input(
                "oldbalanceDest", min_value=0.0, step=100.0, format="%.2f", key="tx_oldbalanceDest"
            )
        with b4:
            newbalance_dest = st.number_input(
                "newbalanceDest", min_value=0.0, step=100.0, format="%.2f", key="tx_newbalanceDest"
            )

        x1, x2, x3 = st.columns([1, 1, 2])
        with x1:
            run_shap = st.checkbox("Run SHAP explanation", value=True)
        with x2:
            run_lime = st.checkbox(
                "Run LIME (optional)",
                value=False,
                help="Optional; skipped automatically when LIME is unavailable on Python 3.15.",
            )
        with x3:
            submitted = st.form_submit_button("Analyze Transaction & Explain", type="primary", use_container_width=True)

    if not submitted:
        st.caption("Choose a preset or enter transaction fields above, then click **Analyze Transaction & Explain**.")
        return

    raw_record = {
        "step": step,
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": oldbalance_org,
        "newbalanceOrig": newbalance_orig,
        "oldbalanceDest": oldbalance_dest,
        "newbalanceDest": newbalance_dest,
    }

    try:
        aligned_df = align_features(raw_record, bundle.feature_names or [])
        scaled_df = prepare_input_df(raw_record, bundle.feature_names or [], bundle.scaler)
        probability = float(predict_fraud_proba(bundle.model, scaled_df)[0])
        risk = evaluate_risk(probability, low_threshold=low_threshold, high_threshold=high_threshold)
    except Exception as exc:
        st.error(f"Scoring failed: {exc}")
        return

    st.divider()
    st.markdown("### Risk Assessment")
    tier = risk["tier"]
    color = TIER_COLORS[tier]
    bg = TIER_BG_COLORS[tier]

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Fraud Probability", f"{risk['probability']:.2%}")
    r2.metric("Risk Score (0–100)", f"{risk['risk_score']:.1f}")
    r3.metric("Decision", risk["decision"])
    with r4:
        st.markdown("**Risk Tier**")
        st.markdown(
            f"<span class='risk-badge' style='color:{color}; background:{bg};'>{tier} RISK</span>",
            unsafe_allow_html=True,
        )

    st.progress(min(max(risk["probability"], 0.0), 1.0))
    st.markdown(
        f"<div class='risk-card'><strong>Reason:</strong> {risk['reason']}<br/>"
        f"<strong>Recommended Action:</strong> {risk['recommended_action']}</div>",
        unsafe_allow_html=True,
    )

    origin_delta = oldbalance_org - newbalance_orig
    dest_delta = newbalance_dest - oldbalance_dest
    with st.expander("Transaction Balance Diagnostics"):
        d1, d2, d3 = st.columns(3)
        d1.metric("Origin Balance Drop", f"{origin_delta:,.2f}", delta=f"{origin_delta - amount:,.2f} vs amount")
        d2.metric("Destination Balance Gain", f"{dest_delta:,.2f}", delta=f"{dest_delta - amount:,.2f} vs amount")
        d3.metric("Model Feature Count", str(len(bundle.feature_names or [])))

    guidance = build_customer_guidance(risk, raw_record)
    with st.expander("Customer Guidance & Recommended Next Steps", expanded=(tier != "LOW")):
        st.markdown(f"**{guidance['headline']}**")
        for step_text in guidance["steps"]:
            st.markdown(f"- {step_text}")
        st.text_area("Copy-ready customer notice", value=guidance["copy_text"], height=140)

    if run_shap or run_lime:
        st.markdown("### Explainable AI (XAI) Breakdown")
        col_shap, col_lime = st.columns(2) if run_lime else (st.container(), None)

        if run_shap:
            with col_shap:
                st.markdown("#### SHAP Feature Contributions")
                with st.spinner("Computing SHAP values..."):
                    shap_res = explain_with_shap(
                        model=bundle.model,
                        X_scaled_row=scaled_df,
                        feature_names=bundle.feature_names or [],
                        background_df=bundle.background_df,
                        top_k=top_k,
                        raw_values=aligned_df,
                    )
                st.caption(f"Explainer: `{shap_res['explainer_type']}`")
                if shap_res.get("base_value") is not None:
                    st.caption(f"Expected baseline value: `{shap_res['base_value']:.4f}`")
                plain_reasons = build_plain_english_reasons(
                    shap_res.get("contributions") or [], raw_record, risk, max_reasons=4
                )
                for r_txt in plain_reasons:
                    st.markdown(f"- {r_txt}")
                if shap_res.get("warning"):
                    st.warning(shap_res["warning"])
                if shap_res.get("figure") is not None:
                    st.pyplot(shap_res["figure"], use_container_width=True)
                    _close_mpl_figure(shap_res["figure"])
                if isinstance(shap_res.get("df"), pd.DataFrame) and not shap_res["df"].empty:
                    st.dataframe(shap_res["df"], use_container_width=True, hide_index=True)

        if run_lime and col_lime is not None:
            with col_lime:
                st.markdown("#### LIME Local Surrogate Explanation")
                with st.spinner("Computing LIME explanation..."):
                    lime_res = explain_with_lime(
                        model=bundle.model,
                        X_scaled_row=scaled_df,
                        feature_names=bundle.feature_names or [],
                        background_df=bundle.background_df,
                        top_k=top_k,
                        raw_values=aligned_df,
                    )
                st.caption(f"Explainer: `{lime_res['explainer_type']}`")
                if lime_res.get("warning"):
                    st.warning(lime_res["warning"])
                if lime_res.get("figure") is not None:
                    st.pyplot(lime_res["figure"], use_container_width=True)
                    _close_mpl_figure(lime_res["figure"])
                if isinstance(lime_res.get("df"), pd.DataFrame) and not lime_res["df"].empty:
                    st.dataframe(lime_res["df"], use_container_width=True, hide_index=True)


def _render_batch_scoring_tab(
    bundle: ArtifactsBundle,
    low_threshold: float,
    high_threshold: float,
) -> None:
    """Tab 3: Batch CSV upload, scoring, tier breakdown, and CSV export."""
    st.subheader("Batch CSV Transaction Scoring")

    if not bundle.is_ready:
        _render_missing_artifacts_notice(bundle)
        return

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.markdown(
            "Upload a CSV containing PaySim columns: "
            + ", ".join(f"`{col}`" for col in INPUT_COLUMNS)
            + "."
        )
    with top_right:
        st.download_button(
            label="Download Sample CSV",
            data=_build_sample_csv_bytes(),
            file_name="sample_transactions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    uploaded_file = st.file_uploader("Choose a transactions CSV file", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV file above (or download and re-upload the sample template) to score a batch.")
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    if raw_df.empty:
        st.warning("The uploaded CSV contains no rows.")
        return

    is_valid, missing_cols = validate_input_columns(raw_df)
    if not is_valid:
        st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
        return

    with st.spinner(f"Scoring {len(raw_df):,} transactions..."):
        try:
            scaled_df = prepare_input_df(raw_df, bundle.feature_names or [], bundle.scaler)
            probs = predict_fraud_proba(bundle.model, scaled_df)
            risk_df = evaluate_batch(probs, low_threshold=low_threshold, high_threshold=high_threshold)
            scored_df = pd.concat([raw_df.reset_index(drop=True), risk_df], axis=1)
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")
            return

    tier_counts = scored_df["risk_tier"].value_counts()
    low_count = int(tier_counts.get("LOW", 0))
    med_count = int(tier_counts.get("MEDIUM", 0))
    high_count = int(tier_counts.get("HIGH", 0))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Scored", f"{len(scored_df):,}")
    m2.metric("LOW (Approve)", f"{low_count:,}")
    m3.metric("MEDIUM (Review)", f"{med_count:,}")
    m4.metric("HIGH (Block)", f"{high_count:,}")

    chart_data = pd.DataFrame(
        {"Count": [low_count, med_count, high_count]},
        index=["LOW", "MEDIUM", "HIGH"],
    )
    st.bar_chart(chart_data)

    tier_filter = st.selectbox("Filter displayed rows by Risk Tier", ["ALL", "HIGH", "MEDIUM", "LOW"])
    view_df = scored_df if tier_filter == "ALL" else scored_df[scored_df["risk_tier"] == tier_filter]
    st.dataframe(view_df.head(500), use_container_width=True, hide_index=True)
    if len(view_df) > 500:
        st.caption(f"Showing first 500 of {len(view_df):,} matching rows. Download CSV for full results.")

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored Results (CSV)",
        data=csv_bytes,
        file_name="fraud_scored_results.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    st.title("🛡️ Digital Fraud Detection & Explainable AI (XAI)")
    st.caption(
        "PaySim transaction fraud scoring with configurable risk tiers, SHAP & LIME local explanations, "
        "and batch CSV processing. Model training runs separately in Google Colab."
    )

    bundle = _cached_load_artifacts(str(PROJECT_ROOT / "models"))
    low_threshold, high_threshold = _render_sidebar(bundle)

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Model Comparison",
            "🔍 Single Transaction Scorer & XAI",
            "📁 Batch CSV Scoring",
        ]
    )

    with tab1:
        _render_model_comparison_tab(bundle)
    with tab2:
        _render_single_scorer_tab(bundle, low_threshold, high_threshold)
    with tab3:
        _render_batch_scoring_tab(bundle, low_threshold, high_threshold)


if __name__ == "__main__":
    main()
