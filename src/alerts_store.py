"""SQLite-backed persistent storage for scored fraud transactions and admin alerts."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils import DATA_DIR

DEFAULT_DB_PATH: Path = DATA_DIR / "alerts.db"
VALID_ALERT_STATUSES: tuple[str, ...] = ("Open", "Approved", "Verified", "Blocked")


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.OperationalError:
        pass
    return conn


def init_db(db_path: Path | None = None) -> Path:
    """Create the alerts table and helpful indexes if they do not exist."""
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                step INTEGER NOT NULL DEFAULT 1,
                type TEXT NOT NULL,
                amount REAL NOT NULL DEFAULT 0.0,
                oldbalanceOrg REAL NOT NULL DEFAULT 0.0,
                newbalanceOrig REAL NOT NULL DEFAULT 0.0,
                oldbalanceDest REAL NOT NULL DEFAULT 0.0,
                newbalanceDest REAL NOT NULL DEFAULT 0.0,
                fraud_probability REAL NOT NULL DEFAULT 0.0,
                risk_score REAL NOT NULL DEFAULT 0.0,
                risk_tier TEXT NOT NULL,
                decision TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                notes TEXT NOT NULL DEFAULT '',
                warnings_json TEXT NOT NULL DEFAULT '[]',
                full_result_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_tier ON alerts (risk_tier);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts (status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_updated ON alerts (updated_at DESC);")
        conn.commit()
    return path


def _row_to_dict(row: sqlite3.Row, include_full_result: bool = True) -> dict[str, Any]:
    """Convert a SQLite row into an API-ready dictionary."""
    try:
        warnings_list = json.loads(row["warnings_json"] or "[]")
    except Exception:
        warnings_list = []

    full_result = None
    if include_full_result and row["full_result_json"]:
        try:
            full_result = json.loads(row["full_result_json"])
        except Exception:
            full_result = None

    return {
        "id": row["id"],
        "transaction": {
            "transaction_id": row["id"],
            "timestamp": row["timestamp"],
            "step": int(row["step"]),
            "type": row["type"],
            "amount": float(row["amount"]),
            "oldbalanceOrg": float(row["oldbalanceOrg"]),
            "newbalanceOrig": float(row["newbalanceOrig"]),
            "oldbalanceDest": float(row["oldbalanceDest"]),
            "newbalanceDest": float(row["newbalanceDest"]),
        },
        "risk": {
            "probability": float(row["fraud_probability"]),
            "risk_score": float(row["risk_score"]),
            "tier": row["risk_tier"],
            "decision": row["decision"],
        },
        "status": row["status"],
        "notes": row["notes"] or "",
        "warnings": warnings_list,
        "full_result": full_result,
        "analyzed_at": row["updated_at"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def upsert_alert(
    analysis_result: dict[str, Any],
    *,
    status: str | None = None,
    notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Insert or update a scored transaction in SQLite."""
    init_db(db_path)
    tx = analysis_result["transaction"]
    risk = analysis_result["risk"]
    tx_id = str(tx["transaction_id"])
    now_iso = datetime.now().isoformat(timespec="seconds")

    resolved_status = status or str(analysis_result.get("alert_status") or ("Approved" if risk["tier"] == "LOW" else "Open"))
    if resolved_status not in VALID_ALERT_STATUSES:
        resolved_status = "Open"

    warnings_json = json.dumps(analysis_result.get("warnings") or [])
    full_result_json = json.dumps(analysis_result)

    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT created_at, notes FROM alerts WHERE id = ?",
            (tx_id,),
        ).fetchone()
        created_at = existing["created_at"] if existing else now_iso
        resolved_notes = notes if notes is not None else (existing["notes"] if existing else "")

        conn.execute(
            """
            INSERT INTO alerts (
                id, timestamp, step, type, amount,
                oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
                fraud_probability, risk_score, risk_tier, decision,
                status, notes, warnings_json, full_result_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                timestamp = excluded.timestamp,
                step = excluded.step,
                type = excluded.type,
                amount = excluded.amount,
                oldbalanceOrg = excluded.oldbalanceOrg,
                newbalanceOrig = excluded.newbalanceOrig,
                oldbalanceDest = excluded.oldbalanceDest,
                newbalanceDest = excluded.newbalanceDest,
                fraud_probability = excluded.fraud_probability,
                risk_score = excluded.risk_score,
                risk_tier = excluded.risk_tier,
                decision = excluded.decision,
                status = excluded.status,
                notes = excluded.notes,
                warnings_json = excluded.warnings_json,
                full_result_json = excluded.full_result_json,
                updated_at = excluded.updated_at
            """,
            (
                tx_id,
                str(tx.get("timestamp") or now_iso),
                int(tx.get("step", 1)),
                str(tx.get("type", "TRANSFER")).upper(),
                float(tx.get("amount", 0.0)),
                float(tx.get("oldbalanceOrg", 0.0)),
                float(tx.get("newbalanceOrig", 0.0)),
                float(tx.get("oldbalanceDest", 0.0)),
                float(tx.get("newbalanceDest", 0.0)),
                float(risk.get("probability", 0.0)),
                float(risk.get("risk_score", 0.0)),
                str(risk.get("tier", "LOW")).upper(),
                str(risk.get("decision", "APPROVE")).upper(),
                resolved_status,
                str(resolved_notes),
                warnings_json,
                full_result_json,
                created_at,
                now_iso,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (tx_id,)).fetchone()

    return _row_to_dict(row, include_full_result=True)


def get_summary_counts(db_path: Path | None = None) -> dict[str, int]:
    """Return aggregate KPI counts across all persisted alerts."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN risk_tier = 'HIGH' THEN 1 ELSE 0 END) AS high,
                SUM(CASE WHEN risk_tier = 'MEDIUM' THEN 1 ELSE 0 END) AS medium,
                SUM(CASE WHEN risk_tier = 'LOW' THEN 1 ELSE 0 END) AS low,
                SUM(CASE WHEN status = 'Open' THEN 1 ELSE 0 END) AS open_alerts,
                SUM(CASE WHEN status = 'Approved' THEN 1 ELSE 0 END) AS approved,
                SUM(CASE WHEN status = 'Verified' THEN 1 ELSE 0 END) AS verified,
                SUM(CASE WHEN status = 'Blocked' THEN 1 ELSE 0 END) AS blocked,
                SUM(CASE WHEN risk_tier IN ('HIGH', 'MEDIUM') AND status = 'Open' THEN 1 ELSE 0 END) AS open_flagged
            FROM alerts
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "high": int(row["high"] or 0),
        "medium": int(row["medium"] or 0),
        "low": int(row["low"] or 0),
        "open": int(row["open_alerts"] or 0),
        "approved": int(row["approved"] or 0),
        "verified": int(row["verified"] or 0),
        "blocked": int(row["blocked"] or 0),
        "open_flagged": int(row["open_flagged"] or 0),
    }


def get_analytics_data(db_path: Path | None = None) -> dict[str, Any]:
    """Return rich dashboard analytics aggregated directly from SQLite."""
    init_db(db_path)
    summary = get_summary_counts(db_path)

    with _connect(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COALESCE(SUM(amount), 0.0) AS total_amount,
                COALESCE(SUM(CASE WHEN risk_tier IN ('HIGH', 'MEDIUM') THEN amount ELSE 0.0 END), 0.0) AS flagged_amount,
                COALESCE(SUM(CASE WHEN risk_tier = 'HIGH' THEN amount ELSE 0.0 END), 0.0) AS high_amount,
                COALESCE(SUM(CASE WHEN status = 'Blocked' THEN amount ELSE 0.0 END), 0.0) AS prevented_amount,
                COALESCE(AVG(risk_score), 0.0) AS avg_risk_score,
                COALESCE(MAX(fraud_probability), 0.0) AS max_prob
            FROM alerts
            """
        ).fetchone()

        type_rows = conn.execute(
            """
            SELECT
                type,
                COUNT(*) AS total,
                SUM(CASE WHEN risk_tier = 'HIGH' THEN 1 ELSE 0 END) AS high,
                SUM(CASE WHEN risk_tier = 'MEDIUM' THEN 1 ELSE 0 END) AS medium,
                SUM(CASE WHEN risk_tier = 'LOW' THEN 1 ELSE 0 END) AS low,
                COALESCE(AVG(fraud_probability), 0.0) AS avg_prob,
                COALESCE(SUM(amount), 0.0) AS total_amount
            FROM alerts
            GROUP BY type
            ORDER BY total DESC
            """
        ).fetchall()

        all_probs_rows = conn.execute("SELECT fraud_probability, timestamp, updated_at, risk_tier, amount FROM alerts ORDER BY updated_at ASC").fetchall()

        recent_flagged_rows = conn.execute(
            """
            SELECT * FROM alerts
            WHERE risk_tier IN ('HIGH', 'MEDIUM')
            ORDER BY updated_at DESC
            LIMIT 6
            """
        ).fetchall()

    # 10-bin fraud probability histogram (0-10%, ..., 90-100%)
    bins = [0] * 10
    timeline_map: dict[str, dict[str, Any]] = {}
    for r in all_probs_rows:
        p = max(0.0, min(1.0, float(r["fraud_probability"] or 0.0)))
        idx = min(9, int(p * 10))
        bins[idx] += 1

        ts_str = str(r["timestamp"] or r["updated_at"] or "")
        day = ts_str[:10] if len(ts_str) >= 10 and ts_str[4:5] == "-" else str(r["updated_at"] or "")[:10]
        if not day:
            day = "Unknown"
        bucket = timeline_map.setdefault(day, {"date": day, "total": 0, "high": 0, "medium": 0, "low": 0, "amount": 0.0})
        bucket["total"] += 1
        tier = str(r["risk_tier"] or "LOW").upper()
        if tier == "HIGH":
            bucket["high"] += 1
        elif tier == "MEDIUM":
            bucket["medium"] += 1
        else:
            bucket["low"] += 1
        bucket["amount"] = round(bucket["amount"] + float(r["amount"] or 0.0), 2)

    timeline = sorted(timeline_map.values(), key=lambda x: x["date"])[-14:]
    total = summary["total"]
    flagged = summary["high"] + summary["medium"]
    high_risk_rate = round((summary["high"] / total) * 100.0, 2) if total > 0 else 0.0
    flagged_rate = round((flagged / total) * 100.0, 2) if total > 0 else 0.0

    return {
        "summary": {
            **summary,
            "flagged": flagged,
            "high_risk_rate": high_risk_rate,
            "flagged_rate": flagged_rate,
            "total_amount": round(float(agg["total_amount"] or 0.0), 2),
            "flagged_amount": round(float(agg["flagged_amount"] or 0.0), 2),
            "high_amount": round(float(agg["high_amount"] or 0.0), 2),
            "prevented_amount": round(float(agg["prevented_amount"] or 0.0), 2),
            "avg_risk_score": round(float(agg["avg_risk_score"] or 0.0), 2),
            "max_probability": round(float(agg["max_prob"] or 0.0), 4),
        },
        "by_tier": [
            {"tier": "HIGH", "count": summary["high"]},
            {"tier": "MEDIUM", "count": summary["medium"]},
            {"tier": "LOW", "count": summary["low"]},
        ],
        "by_status": [
            {"status": "Open", "count": summary["open"]},
            {"status": "Approved", "count": summary["approved"]},
            {"status": "Verified", "count": summary["verified"]},
            {"status": "Blocked", "count": summary["blocked"]},
        ],
        "by_type": [
            {
                "type": str(r["type"]),
                "total": int(r["total"]),
                "high": int(r["high"] or 0),
                "medium": int(r["medium"] or 0),
                "low": int(r["low"] or 0),
                "avg_prob": round(float(r["avg_prob"] or 0.0), 6),
                "total_amount": round(float(r["total_amount"] or 0.0), 2),
            }
            for r in type_rows
        ],
        "prob_histogram": [
            {"label": f"{i * 10}–{(i + 1) * 10}%", "count": bins[i]}
            for i in range(10)
        ],
        "timeline": timeline,
        "recent_alerts": [_row_to_dict(r, include_full_result=False) for r in recent_flagged_rows],
    }


def list_alerts(
    *,
    search: str = "",
    tier: str = "ALL",
    status: str = "ALL",
    tx_type: str = "ALL",
    date_from: str = "",
    date_to: str = "",
    flag_only: bool = False,
    limit: int = 500,
    offset: int = 0,
    include_full_result: bool = False,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query alerts with optional search, risk tier, status, type, date range, and flagged filter."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    q = (search or "").strip()
    if q:
        clauses.append("(LOWER(id) LIKE ? OR LOWER(type) LIKE ? OR LOWER(notes) LIKE ?)")
        like_q = f"%{q.lower()}%"
        params.extend([like_q, like_q, like_q])

    if flag_only:
        clauses.append("risk_tier IN ('HIGH', 'MEDIUM')")

    tier_norm = (tier or "ALL").strip().upper()
    if tier_norm in {"LOW", "MEDIUM", "HIGH"}:
        clauses.append("risk_tier = ?")
        params.append(tier_norm)

    status_norm = (status or "ALL").strip()
    if status_norm in VALID_ALERT_STATUSES:
        clauses.append("status = ?")
        params.append(status_norm)

    type_norm = (tx_type or "ALL").strip().upper()
    if type_norm in {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}:
        clauses.append("type = ?")
        params.append(type_norm)

    df_str = (date_from or "").strip()
    if df_str:
        clauses.append("SUBSTR(REPLACE(timestamp, 'T', ' '), 1, 10) >= ?")
        params.append(df_str[:10])

    dt_str = (date_to or "").strip()
    if dt_str:
        clauses.append("SUBSTR(REPLACE(timestamp, 'T', ' '), 1, 10) <= ?")
        params.append(dt_str[:10])

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM alerts {where_sql} ORDER BY updated_at DESC LIMIT ? OFFSET ?"
    params.append(max(1, min(2000, int(limit))))
    params.append(max(0, int(offset)))

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r, include_full_result=include_full_result) for r in rows]


def get_alert(tx_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single alert record including its full XAI result JSON."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (str(tx_id),)).fetchone()
    if row is None:
        return None
    return _row_to_dict(row, include_full_result=True)


def update_alert(
    tx_id: str,
    *,
    status: str | None = None,
    notes: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Update an alert's status and/or analyst notes in SQLite."""
    init_db(db_path)
    with _connect(db_path) as conn:
        existing = conn.execute("SELECT * FROM alerts WHERE id = ?", (str(tx_id),)).fetchone()
        if existing is None:
            return None

        new_status = existing["status"]
        if status is not None:
            if status not in VALID_ALERT_STATUSES:
                raise ValueError(f"Invalid status '{status}'. Expected one of {VALID_ALERT_STATUSES}.")
            new_status = status

        new_notes = existing["notes"] if notes is None else str(notes).strip()
        now_iso = datetime.now().isoformat(timespec="seconds")

        conn.execute(
            "UPDATE alerts SET status = ?, notes = ?, updated_at = ? WHERE id = ?",
            (new_status, new_notes, now_iso, str(tx_id)),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM alerts WHERE id = ?", (str(tx_id),)).fetchone()
    return _row_to_dict(updated, include_full_result=True)


def delete_alert(tx_id: str, db_path: Path | None = None) -> bool:
    """Delete a single alert by Transaction ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM alerts WHERE id = ?", (str(tx_id),))
        conn.commit()
    return cur.rowcount > 0


def clear_alerts(db_path: Path | None = None) -> int:
    """Delete all stored alerts and return the removed count."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM alerts")
        conn.commit()
    return int(cur.rowcount or 0)


def export_alerts_csv(
    *,
    search: str = "",
    tier: str = "ALL",
    status: str = "ALL",
    tx_type: str = "ALL",
    date_from: str = "",
    date_to: str = "",
    flag_only: bool = False,
    db_path: Path | None = None,
) -> str:
    """Export matching persisted alerts as CSV text."""
    rows = list_alerts(
        search=search,
        tier=tier,
        status=status,
        tx_type=tx_type,
        date_from=date_from,
        date_to=date_to,
        flag_only=flag_only,
        limit=2000,
        include_full_result=False,
        db_path=db_path,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    headers = [
        "transaction_id",
        "timestamp",
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "fraud_probability",
        "risk_score",
        "risk_tier",
        "decision",
        "status",
        "notes",
        "warnings_count",
        "updated_at",
    ]
    writer.writerow(headers)
    for rec in rows:
        tx = rec["transaction"]
        risk = rec["risk"]
        writer.writerow(
            [
                tx["transaction_id"],
                tx["timestamp"],
                tx["step"],
                tx["type"],
                tx["amount"],
                tx["oldbalanceOrg"],
                tx["newbalanceOrig"],
                tx["oldbalanceDest"],
                tx["newbalanceDest"],
                risk["probability"],
                risk["risk_score"],
                risk["tier"],
                risk["decision"],
                rec["status"],
                rec["notes"],
                len(rec["warnings"]),
                rec["updated_at"],
            ]
        )
    return buf.getvalue()
