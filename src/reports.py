"""PDF and CSV report generators for FraudShield AI using pure-Python fpdf2."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from typing import Any, Sequence

from fpdf import FPDF


_REPLACEMENTS = {
    "\u2014": "--",   # em dash
    "\u2013": "-",    # en dash
    "\u2212": "-",    # minus
    "\u2192": "->",   # right arrow
    "\u2265": ">=",   # >=
    "\u2264": "<=",   # <=
    "\u2248": "~=",   # approx
    "\u2022": "-",    # bullet
    "\u00b7": "|",    # middle dot
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u00d7": "x",
    "\u26a0": "!",
    "\u26d4": "!",
    "\u2705": "[OK]",
    "\u0394": "d",
}


def _safe(text: Any) -> str:
    """Convert any text safely into Latin-1 for core PDF fonts."""
    s = str(text if text is not None else "")
    for src, dst in _REPLACEMENTS.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


def _tier_rgb(tier: str) -> tuple[int, int, int]:
    t = str(tier or "LOW").upper()
    if t == "HIGH":
        return (220, 38, 38)
    if t == "MEDIUM":
        return (217, 119, 6)
    return (5, 150, 105)


class _FraudShieldPDF(FPDF):
    def __init__(self, title_text: str, subtitle_text: str = "") -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self._report_title = _safe(title_text)
        self._report_subtitle = _safe(subtitle_text)
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(12, 12, 12)

    def header(self) -> None:
        if self.page_no() == 1:
            self.set_fill_color(15, 23, 42)
            self.rect(0, 0, 210, 26, style="F")
            self.set_fill_color(99, 102, 241)
            self.rect(0, 26, 210, 1.5, style="F")
            self.set_xy(12, 6)
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 15)
            self.cell(0, 7, "FraudShield AI", ln=True)
            self.set_x(12)
            self.set_text_color(199, 210, 254)
            self.set_font("Helvetica", "", 9.5)
            sub = self._report_title
            if self._report_subtitle:
                sub += f"  |  {self._report_subtitle}"
            self.cell(0, 5, _safe(sub), ln=True)
            self.set_xy(150, 7)
            self.set_text_color(148, 163, 184)
            self.set_font("Helvetica", "", 8)
            self.cell(48, 5, _safe(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}"), align="R")
            self.set_y(33)
        else:
            self.set_xy(12, 8)
            self.set_text_color(100, 116, 139)
            self.set_font("Helvetica", "B", 8)
            self.cell(0, 5, _safe(f"FraudShield AI -- {self._report_title}"), ln=True)
            self.set_draw_color(226, 232, 240)
            self.line(12, 13, 198, 13)
            self.set_y(16)

    def footer(self) -> None:
        self.set_y(-11)
        self.set_draw_color(226, 232, 240)
        self.line(12, 285, 198, 285)
        self.set_font("Helvetica", "", 7.5)
        self.set_text_color(100, 116, 139)
        self.cell(140, 5, "Confidential -- Decision-support output only. Combine alerts with human analyst verification.")
        self.cell(0, 5, f"Page {self.page_no()}/{{nb}}", align="R")

    def section_heading(self, title: str) -> None:
        if self.get_y() > 258:
            self.add_page()
        self.ln(2)
        self.set_text_color(30, 41, 59)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 6.5, _safe(title), ln=True)
        self.set_draw_color(99, 102, 241)
        self.set_line_width(0.45)
        y = self.get_y()
        self.line(12, y, 52, y)
        self.set_draw_color(226, 232, 240)
        self.set_line_width(0.2)
        self.line(52, y, 198, y)
        self.ln(2.5)

    def draw_contrib_bars(self, contribs: Sequence[dict[str, Any]], max_items: int = 8) -> None:
        items = list(contribs or [])[:max_items]
        if not items:
            self.set_font("Helvetica", "I", 8.5)
            self.set_text_color(100, 116, 139)
            self.cell(0, 5, "No attribution entries available.", ln=True)
            return

        max_abs = max((abs(float(c.get("contribution", 0.0) or 0.0)) for c in items), default=0.0001) or 0.0001
        bar_area_x = 76
        bar_half_w = 48
        center_x = bar_area_x + bar_half_w

        for item in items:
            if self.get_y() > 268:
                self.add_page()
            label = _safe(item.get("label") or item.get("feature") or "")
            if len(label) > 30:
                label = label[:28] + ".."
            val = float(item.get("contribution", 0.0) or 0.0)
            y = self.get_y()

            # Label
            self.set_xy(12, y)
            self.set_text_color(51, 65, 85)
            self.set_font("Helvetica", "", 8.2)
            self.cell(62, 5.5, label)

            # Track background
            self.set_fill_color(241, 245, 249)
            self.rect(bar_area_x, y + 1.0, bar_half_w * 2, 3.6, style="F")
            # Zero center line
            self.set_draw_color(148, 163, 184)
            self.line(center_x, y + 0.6, center_x, y + 5.0)

            w = max(0.8, (abs(val) / max_abs) * (bar_half_w - 2))
            if val >= 0:
                self.set_fill_color(220, 38, 38)
                self.rect(center_x, y + 1.1, w, 3.4, style="F")
                self.set_text_color(185, 28, 28)
            else:
                self.set_fill_color(13, 148, 136)
                self.rect(center_x - w, y + 1.1, w, 3.4, style="F")
                self.set_text_color(15, 118, 110)

            self.set_xy(174, y)
            self.set_font("Courier", "B", 8)
            self.cell(24, 5.5, f"{val:+.4f}", align="R")
            self.ln(6.2)


def build_transaction_pdf(result: dict[str, Any]) -> bytes:
    """Generate a crisp single-transaction XAI Investigation PDF report."""
    tx = result.get("transaction") or {}
    risk = result.get("risk") or {}
    insights = result.get("insights") or {}
    guidance = result.get("guidance") or {}
    diag = result.get("diagnostics") or {}
    explanations = result.get("explanations") or {}
    shap_exp = explanations.get("shap") or result.get("explanation") or {}
    lime_exp = explanations.get("lime") or {}

    tx_id = str(tx.get("transaction_id") or "N/A")
    tier = str(risk.get("tier") or "LOW").upper()
    decision = str(risk.get("decision") or "REVIEW").upper()
    prob = float(risk.get("probability") or 0.0)
    r, g, b = _tier_rgb(tier)

    pdf = _FraudShieldPDF("Transaction Investigation & XAI Report", f"ID: {tx_id}")
    pdf.alias_nb_pages()
    pdf.add_page()

    # Risk decision banner
    y0 = pdf.get_y()
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(r, g, b)
    pdf.set_line_width(0.6)
    pdf.rect(12, y0, 186, 22, style="DF")
    pdf.set_fill_color(r, g, b)
    pdf.rect(12, y0, 3.5, 22, style="F")

    pdf.set_xy(19, y0 + 3)
    pdf.set_text_color(r, g, b)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(100, 6.5, _safe(f"{tier} RISK  --  DECISION: {decision}"))

    pdf.set_xy(126, y0 + 3)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(68, 6.5, f"{prob * 100:.2f}% Fraud Prob.", align="R")

    pdf.set_xy(19, y0 + 11)
    pdf.set_text_color(71, 85, 105)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.multi_cell(174, 4.3, _safe(risk.get("reason") or ""))
    pdf.set_y(y0 + 25)
    pdf.set_line_width(0.2)

    # Transaction details table
    pdf.section_heading("1. Transaction Details & Balance Diagnostics")
    kv_rows = [
        ("Transaction ID", tx_id, "Timestamp", str(tx.get("timestamp") or "N/A")),
        ("Transaction Type", str(tx.get("type") or "N/A"), "Time Step (Hour)", str(tx.get("step") or 1)),
        ("Amount", f"${float(tx.get('amount') or 0):,.2f}", "Risk Score", f"{float(risk.get('risk_score') or prob * 100):.2f} / 100"),
        ("Origin Old Balance", f"${float(tx.get('oldbalanceOrg') or 0):,.2f}", "Origin New Balance", f"${float(tx.get('newbalanceOrig') or 0):,.2f}"),
        ("Dest. Old Balance", f"${float(tx.get('oldbalanceDest') or 0):,.2f}", "Dest. New Balance", f"${float(tx.get('newbalanceDest') or 0):,.2f}"),
        ("Origin Mismatch", f"${float(diag.get('origin_mismatch') or 0):,.2f}", "Model Version", str(insights.get("model_version") or "N/A")),
        ("Confidence", f"{float(insights.get('confidence') or risk.get('confidence') or 0):.1f}%", "Alert Status", str(result.get("alert_status") or "Open")),
    ]
    for k1, v1, k2, v2 in kv_rows:
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(34, 5.8, _safe(k1), border=0)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(59, 5.8, _safe(v1), border=0)
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(34, 5.8, _safe(k2), border=0)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(59, 5.8, _safe(v2), border=0, ln=True)

    # Warnings if any
    warnings_list = result.get("warnings") or []
    if warnings_list:
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "B", 8.2)
        pdf.set_text_color(180, 83, 9)
        pdf.cell(0, 5, "Input Sanity Warnings:", ln=True)
        pdf.set_font("Helvetica", "", 8)
        for w in warnings_list:
            pdf.multi_cell(0, 4.2, _safe(f"- {w.get('message', '')}"))

    # Plain-English reasons
    pdf.section_heading("2. Key Risk Drivers (Plain-English Summary)")
    pdf.set_font("Helvetica", "", 8.6)
    pdf.set_text_color(30, 41, 59)
    for reason in (shap_exp.get("reasons") or []):
        pdf.set_x(14)
        pdf.multi_cell(182, 4.6, _safe(f"- {reason}"))

    # SHAP chart
    pdf.section_heading(f"3. SHAP Attribution ({shap_exp.get('explainer_type', 'TreeSHAP')})")
    base_v = shap_exp.get("base_value")
    if base_v is not None:
        pdf.set_font("Helvetica", "", 7.8)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 4.5, f"Red bars increase fraud risk | Teal bars decrease fraud risk | Baseline log-odds: {float(base_v):.4f}", ln=True)
    pdf.draw_contrib_bars(shap_exp.get("contributions") or [], max_items=8)

    # LIME chart
    if lime_exp and (lime_exp.get("contributions") or []):
        pdf.section_heading(f"4. LIME Local Explanation ({lime_exp.get('explainer_type', 'LimeTabularExplainer')})")
        if lime_exp.get("warning"):
            pdf.set_font("Helvetica", "I", 7.8)
            pdf.set_text_color(180, 83, 9)
            pdf.multi_cell(0, 4.0, _safe(lime_exp["warning"]))
        pdf.draw_contrib_bars(lime_exp.get("contributions") or [], max_items=8)
        # LIME Rules summary
        rules_items = [c for c in (lime_exp.get("contributions") or []) if c.get("rule")]
        if rules_items:
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(71, 85, 105)
            pdf.cell(0, 4.8, "Local Surrogate Rule Conditions:", ln=True)
            pdf.set_font("Courier", "", 7.5)
            pdf.set_text_color(51, 65, 85)
            for c in rules_items[:6]:
                pdf.cell(0, 4.0, _safe(f"  {c['rule']}  ->  {float(c['contribution']):+.4f}"), ln=True)

    # What-If Counterfactuals
    what_if = result.get("what_if") or []
    if what_if:
        pdf.section_heading("5. What-If Counterfactual Sensitivity")
        for item in what_if:
            pdf.set_font("Helvetica", "B", 8.4)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(0, 4.8, _safe(f"{item.get('scenario', '')}  ({float(item.get('delta_percentage_points', 0)):+.1f} pts)"), ln=True)
            pdf.set_font("Helvetica", "", 8.1)
            pdf.set_text_color(71, 85, 105)
            pdf.set_x(14)
            pdf.multi_cell(182, 4.2, _safe(item.get("summary", "")))

    # Customer guidance
    pdf.section_heading("6. Recommended Action & Customer Guidance")
    pdf.set_font("Helvetica", "B", 8.8)
    pdf.set_text_color(r, g, b)
    pdf.cell(0, 5.2, _safe(guidance.get("headline") or risk.get("recommended_action") or ""), ln=True)
    pdf.set_font("Helvetica", "", 8.4)
    pdf.set_text_color(30, 41, 59)
    for step in (guidance.get("steps") or []):
        pdf.set_x(14)
        pdf.multi_cell(182, 4.4, _safe(f"- {step}"))

    return bytes(pdf.output())


def build_transaction_csv(result: dict[str, Any]) -> str:
    """Export a single transaction analysis and its top SHAP/LIME factors as CSV."""
    tx = result.get("transaction") or {}
    risk = result.get("risk") or {}
    shap_c = (result.get("explanations", {}).get("shap") or result.get("explanation") or {}).get("contributions") or []
    lime_c = (result.get("explanations", {}).get("lime") or {}).get("contributions") or []
    shap_str = "; ".join(f"{c.get('label', c.get('feature'))} ({float(c.get('contribution', 0)):+.4f})" for c in shap_c[:5])
    lime_str = "; ".join(f"{c.get('label', c.get('feature'))} ({float(c.get('contribution', 0)):+.4f})" for c in lime_c[:5])

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "transaction_id", "timestamp", "step", "type", "amount",
        "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
        "fraud_probability", "risk_score", "risk_tier", "decision", "alert_status",
        "top_shap_features", "top_lime_features",
    ])
    writer.writerow([
        tx.get("transaction_id"), tx.get("timestamp"), tx.get("step"), tx.get("type"), tx.get("amount"),
        tx.get("oldbalanceOrg"), tx.get("newbalanceOrig"), tx.get("oldbalanceDest"), tx.get("newbalanceDest"),
        risk.get("probability"), risk.get("risk_score"), risk.get("tier"), risk.get("decision"),
        result.get("alert_status", "Open"), shap_str, lime_str,
    ])
    return buf.getvalue()


def build_alerts_pdf(
    alerts: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    analytics: dict[str, Any] | None = None,
    filters: dict[str, str] | None = None,
) -> bytes:
    """Generate an Alerts & Fraud Analytics Summary PDF report."""
    f = filters or {}
    filter_note = f"Tier: {f.get('tier', 'ALL')} | Status: {f.get('status', 'ALL')}"
    if f.get("search"):
        filter_note += f" | Search: {f['search']}"

    pdf = _FraudShieldPDF("Fraud Alerts & Analytics Report", filter_note)
    pdf.alias_nb_pages()
    pdf.add_page()

    # KPI boxes
    pdf.section_heading("1. Executive Summary KPIs")
    kpis = [
        ("Total Scored", str(summary.get("total", 0)), (71, 85, 105)),
        ("High Risk", str(summary.get("high", 0)), (220, 38, 38)),
        ("Medium Risk", str(summary.get("medium", 0)), (217, 119, 6)),
        ("Low Risk", str(summary.get("low", 0)), (5, 150, 105)),
        ("Open Alerts", str(summary.get("open", 0)), (99, 102, 241)),
    ]
    box_w = 34.8
    y = pdf.get_y()
    for i, (label, val, color) in enumerate(kpis):
        x = 12 + i * (box_w + 3)
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(226, 232, 240)
        pdf.rect(x, y, box_w, 17, style="DF")
        pdf.set_fill_color(*color)
        pdf.rect(x, y, box_w, 1.8, style="F")
        pdf.set_xy(x + 2, y + 3.2)
        pdf.set_text_color(100, 116, 139)
        pdf.set_font("Helvetica", "B", 7.2)
        pdf.cell(box_w - 4, 4, label.upper())
        pdf.set_xy(x + 2, y + 8)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(box_w - 4, 7, val)
    pdf.set_y(y + 21)

    if analytics and analytics.get("by_type"):
        pdf.section_heading("2. Risk Breakdown by Transaction Type")
        pdf.set_fill_color(241, 245, 249)
        pdf.set_font("Helvetica", "B", 7.8)
        pdf.set_text_color(51, 65, 85)
        headers = [("Type", 34), ("Total", 22), ("High", 20), ("Medium", 22), ("Low", 20), ("Avg Prob.", 26), ("Total Amount", 42)]
        for text, w in headers:
            pdf.cell(w, 6, text, border=1, fill=True, align="R" if text != "Type" else "L")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for row in analytics["by_type"]:
            pdf.cell(34, 5.5, _safe(row["type"]), border=1)
            pdf.cell(22, 5.5, str(row["total"]), border=1, align="R")
            pdf.cell(20, 5.5, str(row["high"]), border=1, align="R")
            pdf.cell(22, 5.5, str(row["medium"]), border=1, align="R")
            pdf.cell(20, 5.5, str(row["low"]), border=1, align="R")
            pdf.cell(26, 5.5, f"{float(row.get('avg_prob', 0)) * 100:.2f}%", border=1, align="R")
            pdf.cell(42, 5.5, f"${float(row.get('total_amount', 0)):,.2f}", border=1, align="R")
            pdf.ln()

    pdf.section_heading(f"3. Transaction & Alert Records ({len(alerts)} shown, capped at 100)")
    if not alerts:
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 6, "No matching alerts found.", ln=True)
    else:
        cols = [("Transaction ID", 37), ("Time", 27), ("Type", 21), ("Amount", 26), ("Prob.", 17), ("Tier", 17), ("Status", 20), ("Decision", 21)]
        pdf.set_fill_color(15, 23, 42)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 7.3)
        for text, w in cols:
            pdf.cell(w, 6, text, border=1, fill=True, align="R" if text in {"Amount", "Prob."} else "L")
        pdf.ln()
        pdf.set_font("Helvetica", "", 7.3)
        for idx, rec in enumerate(list(alerts)[:100]):
            if pdf.get_y() > 270:
                pdf.add_page()
            tx = rec.get("transaction") or {}
            risk = rec.get("risk") or {}
            if idx % 2 == 1:
                pdf.set_fill_color(248, 250, 252)
            else:
                pdf.set_fill_color(255, 255, 255)
            pdf.set_text_color(30, 41, 59)
            tx_id = _safe(rec.get("id") or tx.get("transaction_id") or "")[:20]
            ts = _safe(str(tx.get("timestamp") or rec.get("analyzed_at") or "").replace("T", " ")[:16])
            pdf.cell(37, 5.2, tx_id, border=1, fill=True)
            pdf.cell(27, 5.2, ts, border=1, fill=True)
            pdf.cell(21, 5.2, _safe(tx.get("type") or ""), border=1, fill=True)
            pdf.cell(26, 5.2, f"${float(tx.get('amount') or 0):,.2f}", border=1, fill=True, align="R")
            pdf.cell(17, 5.2, f"{float(risk.get('probability') or 0) * 100:.1f}%", border=1, fill=True, align="R")
            tr, tg, tb = _tier_rgb(risk.get("tier") or "LOW")
            pdf.set_text_color(tr, tg, tb)
            pdf.cell(17, 5.2, _safe(risk.get("tier") or "LOW"), border=1, fill=True)
            pdf.set_text_color(30, 41, 59)
            pdf.cell(20, 5.2, _safe(rec.get("status") or "Open"), border=1, fill=True)
            pdf.cell(21, 5.2, _safe(risk.get("decision") or ""), border=1, fill=True)
            pdf.ln()

    return bytes(pdf.output())


def build_batch_pdf(batch_summary: dict[str, Any], rows: Sequence[dict[str, Any]]) -> bytes:
    """Generate a PDF summary report for a CSV batch detection run."""
    pdf = _FraudShieldPDF("CSV Batch Fraud Detection Report", f"{batch_summary.get('total', len(rows))} transactions scored")
    pdf.alias_nb_pages()
    pdf.add_page()

    pdf.section_heading("1. Batch Scoring Summary")
    kpis = [
        ("Total Scored", str(batch_summary.get("total", len(rows))), (71, 85, 105)),
        ("High Risk", str(batch_summary.get("high", 0)), (220, 38, 38)),
        ("Medium Risk", str(batch_summary.get("medium", 0)), (217, 119, 6)),
        ("Low Risk", str(batch_summary.get("low", 0)), (5, 150, 105)),
        ("Time (ms)", f"{float(batch_summary.get('processing_time_ms', 0)):.1f}", (99, 102, 241)),
    ]
    box_w = 34.8
    y = pdf.get_y()
    for i, (label, val, color) in enumerate(kpis):
        x = 12 + i * (box_w + 3)
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(226, 232, 240)
        pdf.rect(x, y, box_w, 17, style="DF")
        pdf.set_fill_color(*color)
        pdf.rect(x, y, box_w, 1.8, style="F")
        pdf.set_xy(x + 2, y + 3.2)
        pdf.set_text_color(100, 116, 139)
        pdf.set_font("Helvetica", "B", 7.2)
        pdf.cell(box_w - 4, 4, label.upper())
        pdf.set_xy(x + 2, y + 8)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(box_w - 4, 7, val)
    pdf.set_y(y + 22)

    # Sort highest fraud probability first for executive review.
    sorted_rows = sorted(rows, key=lambda r: float(r.get("fraud_probability", 0) or 0), reverse=True)
    pdf.section_heading(f"2. Scored Transactions (sorted by risk, top {min(120, len(sorted_rows))} shown)")
    cols = [("Transaction ID", 32), ("Type", 20), ("Amount", 25), ("Prob.", 16), ("Tier", 16), ("Decision", 19), ("Top SHAP Drivers", 58)]
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 7.1)
    for text, w in cols:
        pdf.cell(w, 6, text, border=1, fill=True, align="R" if text in {"Amount", "Prob."} else "L")
    pdf.ln()
    pdf.set_font("Helvetica", "", 6.9)
    for idx, r in enumerate(sorted_rows[:120]):
        if pdf.get_y() > 270:
            pdf.add_page()
        fill = idx % 2 == 1
        if fill:
            pdf.set_fill_color(248, 250, 252)
        else:
            pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(32, 5.2, _safe(r.get("transaction_id", ""))[:18], border=1, fill=fill)
        pdf.cell(20, 5.2, _safe(r.get("type", "")), border=1, fill=fill)
        pdf.cell(25, 5.2, f"${float(r.get('amount') or 0):,.2f}", border=1, fill=fill, align="R")
        pdf.cell(16, 5.2, f"{float(r.get('fraud_probability') or 0) * 100:.1f}%", border=1, fill=fill, align="R")
        tr, tg, tb = _tier_rgb(r.get("risk_tier") or "LOW")
        pdf.set_text_color(tr, tg, tb)
        pdf.cell(16, 5.2, _safe(r.get("risk_tier", "")), border=1, fill=fill)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(19, 5.2, _safe(r.get("decision", "")), border=1, fill=fill)
        pdf.cell(58, 5.2, _safe(r.get("top_shap_features", ""))[:40], border=1, fill=fill)
        pdf.ln()

    return bytes(pdf.output())
