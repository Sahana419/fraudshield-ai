"""Risk scoring engine translating fraud probabilities into actionable tiers."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

TIER_COLORS: dict[str, str] = {
    "LOW": "#0f766e",     # Teal
    "MEDIUM": "#b45309",  # Amber
    "HIGH": "#b91c1c",    # Crimson
}

TIER_BG_COLORS: dict[str, str] = {
    "LOW": "#ccfbf1",
    "MEDIUM": "#fef3c7",
    "HIGH": "#fee2e2",
}


def validate_thresholds(low_threshold: float, high_threshold: float) -> tuple[float, float]:
    """Ensure ``0.0 <= low_threshold < high_threshold <= 1.0``."""
    low = float(low_threshold)
    high = float(high_threshold)
    if not (0.0 <= low <= 1.0 and 0.0 <= high <= 1.0):
        raise ValueError("Thresholds must be between 0.0 and 1.0.")
    if low >= high:
        raise ValueError(
            f"low_threshold ({low:.2f}) must be strictly less than high_threshold ({high:.2f})."
        )
    return low, high


def evaluate_risk(
    probability: float,
    low_threshold: float = 0.30,
    high_threshold: float = 0.70,
) -> dict[str, Any]:
    """Convert a fraud probability into a risk score, tier, decision, and reason.

    Parameters
    ----------
    probability:
        Predicted probability of fraud in ``[0.0, 1.0]``.
    low_threshold:
        Upper bound (exclusive) for the ``LOW`` / ``APPROVE`` tier.
    high_threshold:
        Lower bound (inclusive) for the ``HIGH`` / ``BLOCK`` tier.
    """
    low, high = validate_thresholds(low_threshold, high_threshold)

    try:
        prob = float(probability)
    except (TypeError, ValueError):
        prob = 0.0

    if np.isnan(prob) or np.isinf(prob):
        prob = 0.0
    prob = float(np.clip(prob, 0.0, 1.0))
    risk_score = round(prob * 100.0, 2)

    if prob < low:
        tier = "LOW"
        decision = "APPROVE"
        status_badge = "CLEARED"
        default_alert_status = "Approved"
        reason = (
            f"Fraud probability ({prob:.1%}) is below the low-risk threshold ({low:.0%}). "
            "Transaction exhibits normal patterns."
        )
        recommended_action = "Auto-approve transaction and continue standard monitoring."
    elif prob < high:
        tier = "MEDIUM"
        decision = "REVIEW"
        status_badge = "REVIEW"
        default_alert_status = "Open"
        reason = (
            f"Fraud probability ({prob:.1%}) falls between {low:.0%} and {high:.0%}. "
            "Manual analyst review or step-up authentication is advised."
        )
        recommended_action = "Hold briefly for step-up verification (OTP/2FA) or analyst review."
    else:
        tier = "HIGH"
        decision = "BLOCK"
        status_badge = "FLAGGED"
        default_alert_status = "Open"
        reason = (
            f"Fraud probability ({prob:.1%}) meets or exceeds the high-risk threshold ({high:.0%}). "
            "Strong indicators of anomalous or fraudulent activity."
        )
        recommended_action = "Block transaction immediately, notify account holder, and open an alert."

    # Model decision certainty (distance from 50/50 ambiguity).
    confidence = round(max(prob, 1.0 - prob) * 100.0, 1)

    return {
        "probability": prob,
        "risk_score": risk_score,
        "confidence": confidence,
        "tier": tier,
        "decision": decision,
        "status_badge": status_badge,
        "default_alert_status": default_alert_status,
        "reason": reason,
        "recommended_action": recommended_action,
        "low_threshold": low,
        "high_threshold": high,
    }


def build_customer_guidance(
    risk: dict[str, Any],
    transaction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate clear customer-facing next steps and a copyable summary message."""
    tier = str(risk.get("tier", "LOW")).upper()
    tx = transaction or {}
    tx_id = str(tx.get("transaction_id") or "N/A")
    tx_type = str(tx.get("type") or "transaction").upper()
    try:
        amount = float(tx.get("amount", 0.0))
        amount_str = f"${amount:,.2f}"
    except (TypeError, ValueError):
        amount_str = "N/A"
    prob_str = f"{float(risk.get('probability', 0.0)):.1%}"

    if tier == "HIGH":
        headline = "Immediate Protective Action Required"
        steps = [
            f"Do NOT authorize {tx_type} {tx_id} ({amount_str}) if you did not initiate it.",
            "Immediately freeze your card or temporarily lock outgoing transfers in your banking app.",
            "Never share one-time passwords (OTP), PINs, or login codes with anyone calling or texting you.",
            "Change your online banking password and review your last 24 hours of account activity.",
            f"Contact 24/7 Fraud Support right away and quote Reference ID: {tx_id}.",
        ]
    elif tier == "MEDIUM":
        headline = "Verification Recommended Before Proceeding"
        steps = [
            f"Confirm whether you intentionally requested {tx_type} {tx_id} for {amount_str}.",
            "Complete step-up verification (OTP / 2FA) directly inside the official banking app.",
            "Double-check the recipient account details and transfer amount before approving.",
            "If anything looks unfamiliar, cancel the transaction and contact Fraud Support immediately.",
        ]
    else:
        headline = "No Immediate Action Needed"
        steps = [
            f"Transaction {tx_id} ({tx_type}, {amount_str}) appears consistent with normal activity.",
            "Keep real-time SMS/push transaction alerts enabled for ongoing account protection.",
            "If you do not recognize this transaction, report it immediately via your banking app.",
        ]

    bullet_lines = "\n".join(f"- {step}" for step in steps)
    copy_text = (
        f"FraudShield Security Notice — {tier} RISK ({risk.get('decision', 'REVIEW')})\n"
        f"Reference ID: {tx_id}\n"
        f"Transaction: {tx_type} | Amount: {amount_str} | Fraud Probability: {prob_str}\n\n"
        f"Next Steps:\n{bullet_lines}"
    )

    return {
        "headline": headline,
        "steps": steps,
        "copy_text": copy_text,
    }


def evaluate_batch(
    probabilities: Sequence[float] | np.ndarray,
    low_threshold: float = 0.30,
    high_threshold: float = 0.70,
) -> pd.DataFrame:
    """Evaluate risk tiers and decisions for a batch of fraud probabilities."""
    validate_thresholds(low_threshold, high_threshold)
    rows = [
        evaluate_risk(p, low_threshold=low_threshold, high_threshold=high_threshold)
        for p in probabilities
    ]
    if not rows:
        return pd.DataFrame(
            columns=["fraud_probability", "risk_score", "risk_tier", "decision", "reason"]
        )
    return pd.DataFrame(
        [
            {
                "fraud_probability": r["probability"],
                "risk_score": r["risk_score"],
                "risk_tier": r["tier"],
                "decision": r["decision"],
                "reason": r["reason"],
            }
            for r in rows
        ]
    )
