"""SQLite-backed admin authentication, sessions, and audit logs for FraudShield AI.

Uses only Python standard library cryptography (salted PBKDF2-HMAC-SHA256 + SHA-256
hashed opaque session tokens) so it works reliably on Windows with zero extra C DLLs.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import os
import secrets
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.utils import DATA_DIR

DEFAULT_DB_PATH: Path = DATA_DIR / "alerts.db"
SESSION_COOKIE_NAME = "fs_session"
SESSION_TTL_HOURS = 24
PBKDF2_ITERATIONS = 200_000
VALID_ROLES: tuple[str, ...] = ("admin", "analyst")

# Seeded default credentials (displayed on login screen for local demo/admin setup).
DEFAULT_ADMIN_USERNAME = os.environ.get("FRAUDSHIELD_ADMIN_USER", "admin")
DEFAULT_ADMIN_PASSWORD = os.environ.get("FRAUDSHIELD_ADMIN_PASSWORD", "FraudShield@2026")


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


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return dk.hex(), salt.hex()


def _verify_password(password: str, expected_hash_hex: str, salt_hex: str) -> bool:
    computed_hex, _ = _hash_password(password, salt_hex)
    return hmac.compare_digest(computed_hex, expected_hash_hex)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def init_auth_db(db_path: Path | None = None) -> Path:
    """Create users, sessions, and audit_logs tables and seed the default admin."""
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL DEFAULT 'analyst',
                password_hash TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                display_name TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor_username TEXT NOT NULL DEFAULT 'public',
                actor_role TEXT NOT NULL DEFAULT 'guest',
                action TEXT NOT NULL,
                target_type TEXT NOT NULL DEFAULT '',
                target_id TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '',
                ip_address TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_logs (id DESC);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs (action);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_exp ON sessions (expires_at);")

        # Seed default admin if no users exist yet.
        count_row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        if int(count_row["cnt"] or 0) == 0:
            pw_hash, pw_salt = _hash_password(DEFAULT_ADMIN_PASSWORD)
            now_iso = datetime.now().isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO users (username, display_name, role, password_hash, password_salt, created_at)
                VALUES (?, ?, 'admin', ?, ?, ?)
                """,
                (DEFAULT_ADMIN_USERNAME, "System Administrator", pw_hash, pw_salt, now_iso),
            )
            conn.execute(
                """
                INSERT INTO audit_logs (timestamp, actor_username, actor_role, action, target_type, target_id, details, ip_address)
                VALUES (?, 'system', 'system', 'SEED_ADMIN', 'user', ?, 'Default administrator account initialized.', '127.0.0.1')
                """,
                (now_iso, DEFAULT_ADMIN_USERNAME),
            )
        conn.commit()
    return path


def _user_row_public(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "username": row["username"],
        "display_name": row["display_name"] or row["username"],
        "role": row["role"],
        "created_at": row["created_at"],
        "last_login_at": row["last_login_at"],
    }


def authenticate_user(
    username: str,
    password: str,
    *,
    db_path: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify credentials and create a persistent session token on success."""
    init_auth_db(db_path)
    uname = (username or "").strip().lower()
    if not uname or not password:
        return None, None

    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE LOWER(username) = ?",
            (uname,),
        ).fetchone()
        if row is None:
            return None, None
        if not _verify_password(password, row["password_hash"], row["password_salt"]):
            return None, None

        now = datetime.now()
        now_iso = now.isoformat(timespec="seconds")
        exp_iso = (now + timedelta(hours=SESSION_TTL_HOURS)).isoformat(timespec="seconds")
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)

        # Clean expired sessions opportunistically.
        conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now_iso,))
        conn.execute(
            "UPDATE users SET last_login_at = ? WHERE id = ?",
            (now_iso, int(row["id"])),
        )
        conn.execute(
            """
            INSERT INTO sessions (token_hash, user_id, username, display_name, role, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                token_hash,
                int(row["id"]),
                row["username"],
                row["display_name"] or row["username"],
                row["role"],
                now_iso,
                exp_iso,
            ),
        )
        conn.commit()
        user_dict = _user_row_public(row)
        user_dict["last_login_at"] = now_iso
        return user_dict, raw_token


def get_session_user(token: str | None, *, db_path: Path | None = None) -> dict[str, Any] | None:
    """Resolve an opaque session token into the authenticated user dict, or None."""
    if not token:
        return None
    init_auth_db(db_path)
    now_iso = datetime.now().isoformat(timespec="seconds")
    token_hash = _hash_token(token)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE token_hash = ? AND expires_at >= ?",
            (token_hash, now_iso),
        ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["user_id"]),
            "username": row["username"],
            "display_name": row["display_name"] or row["username"],
            "role": row["role"],
            "expires_at": row["expires_at"],
        }


def revoke_session(token: str | None, *, db_path: Path | None = None) -> bool:
    """Delete a session token (logout)."""
    if not token:
        return False
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))
        conn.commit()
    return cur.rowcount > 0


def list_users(*, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
    return [_user_row_public(r) for r in rows]


def create_user(
    username: str,
    password: str,
    *,
    display_name: str = "",
    role: str = "analyst",
    db_path: Path | None = None,
) -> dict[str, Any]:
    init_auth_db(db_path)
    uname = (username or "").strip()
    if len(uname) < 3 or len(uname) > 40 or not all(ch.isalnum() or ch in "._-" for ch in uname):
        raise ValueError("Username must be 3–40 chars (letters, numbers, ., _, -).")
    if len(password or "") < 6:
        raise ValueError("Password must be at least 6 characters long.")
    role_norm = (role or "analyst").strip().lower()
    if role_norm not in VALID_ROLES:
        raise ValueError(f"Role must be one of {VALID_ROLES}.")

    pw_hash, pw_salt = _hash_password(password)
    now_iso = datetime.now().isoformat(timespec="seconds")
    disp = (display_name or uname).strip()

    with _connect(db_path) as conn:
        exists = conn.execute("SELECT id FROM users WHERE LOWER(username) = ?", (uname.lower(),)).fetchone()
        if exists is not None:
            raise ValueError(f"Username '{uname}' already exists.")
        cur = conn.execute(
            """
            INSERT INTO users (username, display_name, role, password_hash, password_salt, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (uname, disp, role_norm, pw_hash, pw_salt, now_iso),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _user_row_public(row)


def change_password(
    user_id: int,
    old_password: str,
    new_password: str,
    *,
    db_path: Path | None = None,
) -> bool:
    init_auth_db(db_path)
    if len(new_password or "") < 6:
        raise ValueError("New password must be at least 6 characters long.")
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if row is None:
            return False
        if not _verify_password(old_password, row["password_hash"], row["password_salt"]):
            raise ValueError("Current password is incorrect.")
        pw_hash, pw_salt = _hash_password(new_password)
        conn.execute(
            "UPDATE users SET password_hash = ?, password_salt = ? WHERE id = ?",
            (pw_hash, pw_salt, int(user_id)),
        )
        conn.commit()
    return True


def delete_user(user_id: int, *, db_path: Path | None = None) -> tuple[bool, str]:
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        target = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if target is None:
            return False, "User not found."
        if target["role"] == "admin":
            admins = conn.execute("SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin'").fetchone()
            if int(admins["cnt"] or 0) <= 1:
                raise ValueError("Cannot delete the last administrator account.")
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (int(user_id),))
        conn.execute("DELETE FROM users WHERE id = ?", (int(user_id),))
        conn.commit()
        return True, target["username"]


def log_audit(
    action: str,
    *,
    user: dict[str, Any] | None = None,
    target_type: str = "",
    target_id: str = "",
    details: str = "",
    ip_address: str = "",
    db_path: Path | None = None,
) -> None:
    """Append an immutable audit log record to SQLite."""
    try:
        init_auth_db(db_path)
        now_iso = datetime.now().isoformat(timespec="seconds")
        actor_username = str((user or {}).get("username") or "public")
        actor_role = str((user or {}).get("role") or "guest")
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    timestamp, actor_username, actor_role, action,
                    target_type, target_id, details, ip_address
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    actor_username,
                    actor_role,
                    str(action).upper(),
                    str(target_type),
                    str(target_id),
                    str(details)[:800],
                    str(ip_address),
                ),
            )
            conn.commit()
    except Exception:
        # Never crash primary request flow on audit write failure.
        pass


def list_audit_logs(
    *,
    search: str = "",
    action: str = "ALL",
    limit: int = 250,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_auth_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    q = (search or "").strip()
    if q:
        clauses.append(
            "(LOWER(actor_username) LIKE ? OR LOWER(action) LIKE ? OR LOWER(target_id) LIKE ? OR LOWER(details) LIKE ?)"
        )
        like_q = f"%{q.lower()}%"
        params.extend([like_q, like_q, like_q, like_q])

    act = (action or "ALL").strip().upper()
    if act and act != "ALL":
        clauses.append("action = ?")
        params.append(act)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM audit_logs {where_sql} ORDER BY id DESC LIMIT ?"
    params.append(max(1, min(2000, int(limit))))

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [
        {
            "id": int(r["id"]),
            "timestamp": r["timestamp"],
            "actor_username": r["actor_username"],
            "actor_role": r["actor_role"],
            "action": r["action"],
            "target_type": r["target_type"],
            "target_id": r["target_id"],
            "details": r["details"],
            "ip_address": r["ip_address"],
        }
        for r in rows
    ]


def get_audit_actions(*, db_path: Path | None = None) -> list[str]:
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT action FROM audit_logs ORDER BY action ASC").fetchall()
    return [str(r["action"]) for r in rows]


def export_audit_logs_csv(
    *,
    search: str = "",
    action: str = "ALL",
    db_path: Path | None = None,
) -> str:
    rows = list_audit_logs(search=search, action=action, limit=2000, db_path=db_path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "timestamp", "actor_username", "actor_role", "action", "target_type", "target_id", "details", "ip_address"])
    for r in rows:
        writer.writerow([
            r["id"],
            r["timestamp"],
            r["actor_username"],
            r["actor_role"],
            r["action"],
            r["target_type"],
            r["target_id"],
            r["details"],
            r["ip_address"],
        ])
    return buf.getvalue()
