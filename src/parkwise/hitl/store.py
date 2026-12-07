"""SQLite storage for approval requests and the notifications sent back to chat sessions.

A decision changes the request and the reservation in one transaction, and only while both are still
pending, so a second click on an e-mail link (or two administrators at once) cannot decide twice."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from parkwise.db.repository import ParkingRepository
from parkwise.hitl.messages import ApprovalRequest

TS = "%Y-%m-%d %H:%M:%S"
_TABLES = {"day_pass": "day_pass_reservations", "charging": "charging_reservations"}
_NEW_STATUS = {"approve": ("approved", "awaiting_payment"), "refuse": ("refused", "refused"),
               "expire": ("expired", "cancelled")}


def utc_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class ApprovalStore:
    def __init__(self, repo: ParkingRepository, now: Callable[[], datetime] = utc_now):
        self.repo, self.now = repo, now

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.repo.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # --------------------------------------------------------------- requests
    def create(self, req: ApprovalRequest, token_hash: str) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO approval_requests (kind, reservation_id, reference, session_id, token_hash, status, "
                "created_at) VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                (req.kind, req.reservation_id, req.reference, req.session_id, token_hash, self.now().strftime(TS)))
            return cur.lastrowid

    def set_delivery(self, reference: str, assessment: str, email_status: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE approval_requests SET assessment = ?, email_status = ? WHERE reference = ?",
                      (assessment, email_status, reference))

    def get(self, reference: str) -> dict | None:
        """The request joined with its reservation (keys of the reservation under 'reservation')."""
        with self._conn() as c:
            row = c.execute("SELECT * FROM approval_requests WHERE reference = ?", (reference.upper(),)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["reservation"] = self.repo.get_reservation(out["kind"], out["reservation_id"]) or {}
        return out

    def list(self, status: str | None = None, limit: int = 50) -> list[dict]:
        sql, args = "SELECT reference FROM approval_requests", []
        if status:
            sql, args = sql + " WHERE status = ?", [status]
        sql += " ORDER BY request_id DESC LIMIT ?"
        with self._conn() as c:
            refs = [r[0] for r in c.execute(sql, (*args, limit))]
        return [r for r in (self.get(ref) for ref in refs) if r]

    def decide(self, reference: str, action: str, reason: str | None, decided_by: str) -> dict | None:
        """Apply approve / refuse / expire. Returns the updated request, or None if it was not pending."""
        status, reservation_status = _NEW_STATUS[action]
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT kind, reservation_id FROM approval_requests WHERE reference = ? "
                            "AND status = 'pending'", (reference.upper(),)).fetchone()
            if not row:
                return None
            c.execute("UPDATE approval_requests SET status = ?, reason = ?, decided_by = ?, decided_at = ? "
                      "WHERE reference = ?", (status, reason, decided_by, self.now().strftime(TS), reference.upper()))
            c.execute(f"UPDATE {_TABLES[row['kind']]} SET status = ? WHERE reservation_id = ? "
                      "AND status = 'pending_approval'", (reservation_status, row["reservation_id"]))
        return self.get(reference)

    def stale(self, timeout_min: int) -> list[str]:
        """References of requests pending for longer than the timeout."""
        cutoff = (self.now() - timedelta(minutes=timeout_min)).strftime(TS)
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT reference FROM approval_requests WHERE status = 'pending' "
                                            "AND created_at < ?", (cutoff,))]

    # ---------------------------------------------------------- notifications
    def notify(self, session_id: str, reference: str, message: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO notifications (session_id, reference, message, created_at) VALUES (?, ?, ?, ?)",
                      (session_id, reference, message, self.now().strftime(TS)))

    def pop_notifications(self, session_id: str) -> list[dict]:
        """Undelivered notifications of a session, oldest first; marks them delivered."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            rows = [dict(r) for r in c.execute(
                "SELECT notification_id, reference, message, created_at FROM notifications "
                "WHERE session_id = ? AND delivered_at IS NULL ORDER BY notification_id", (session_id,))]
            if rows:
                c.execute(f"UPDATE notifications SET delivered_at = ? WHERE notification_id IN "
                          f"({','.join('?' * len(rows))})",
                          (self.now().strftime(TS), *[r["notification_id"] for r in rows]))
        return rows
