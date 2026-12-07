"""Schema changes for Stage 2 (human-in-the-loop approval), applied to existing databases at start-up.

A Stage 1 database lives on a Docker volume and must keep its data, so it is upgraded in place:
- the two reservation tables get the new statuses 'pending_approval' and 'refused'. SQLite cannot change a
  CHECK constraint, so each table is rebuilt (create new, copy, drop old, rename), as the SQLite docs advise;
- the approval and notification tables are created if missing.
Running it again changes nothing."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

HITL_SCHEMA = """
-- One row per reservation sent to the administrator. Times are real UTC time, not the demo clock.
CREATE TABLE IF NOT EXISTS approval_requests (
    request_id      INTEGER PRIMARY KEY,
    kind            TEXT NOT NULL CHECK (kind IN ('day_pass', 'charging')),
    reservation_id  INTEGER NOT NULL,
    reference       TEXT NOT NULL UNIQUE,             -- DP-000123 / CH-000045
    session_id      TEXT NOT NULL,                    -- chat session to notify
    token_hash      TEXT NOT NULL,                    -- sha256 of the secret in the e-mail links
    status          TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'refused', 'expired')),
    assessment      TEXT,                             -- admin agent's note in the e-mail
    email_status    TEXT,                             -- sent / disabled / failed: ...
    decided_by      TEXT,                             -- email_link / admin_page / admin_agent / api / timeout
    reason          TEXT,
    created_at      TIMESTAMP NOT NULL,
    decided_at      TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_requests (status, created_at);

-- Messages from the admin agent to a chat session (delivered with the next answer or by polling).
CREATE TABLE IF NOT EXISTS notifications (
    notification_id INTEGER PRIMARY KEY,
    session_id      TEXT NOT NULL,
    reference       TEXT,
    message         TEXT NOT NULL,
    created_at      TIMESTAMP NOT NULL,
    delivered_at    TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_notifications_session ON notifications (session_id, delivered_at);
"""

_RESERVATION_TABLES = ("day_pass_reservations", "charging_reservations")
_INDEXES = {
    "day_pass_reservations": "CREATE INDEX IF NOT EXISTS idx_day_pass_date ON day_pass_reservations (pass_date, status)",
    "charging_reservations": ("CREATE INDEX IF NOT EXISTS idx_charging_charger_time "
                              "ON charging_reservations (charger_id, start_ts, end_ts)"),
}


def _create_statement(table: str) -> str:
    from parkwise.db.seed import SCHEMA  # imported here: seed imports this module

    m = re.search(rf"CREATE TABLE {table} \(.*?\n\);", SCHEMA, re.S)
    if not m:
        raise RuntimeError(f"{table} not found in the schema")
    return m.group(0)


def needs_status_upgrade(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
    return bool(row) and "pending_approval" not in row[0]


def migrate(db_path: Path | str) -> list[str]:
    """Upgrade the database in place. Returns the list of changes made (empty when up to date)."""
    changes: list[str] = []
    conn = sqlite3.connect(db_path, timeout=10)
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN IMMEDIATE")
        for table in _RESERVATION_TABLES:
            if not needs_status_upgrade(conn, table):
                continue
            columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
            create = _create_statement(table).replace(f"CREATE TABLE {table}", f"CREATE TABLE {table}_new", 1)
            conn.execute(create)
            cols = ", ".join(columns)
            conn.execute(f"INSERT INTO {table}_new ({cols}) SELECT {cols} FROM {table}")
            conn.execute(f"DROP TABLE {table}")
            conn.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
            conn.execute(_INDEXES[table])
            changes.append(f"{table}: statuses pending_approval and refused added")
        before = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        for stmt in HITL_SCHEMA.split(";"):
            if stmt.strip():
                conn.execute(stmt)
        changes += [f"{t}: created" for t in ("approval_requests", "notifications") if t not in before]
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return changes
