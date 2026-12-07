"""SQLite access for dynamic data: prices, rules, live availability and reservations."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from parkwise.clock import Clock
from parkwise.pricing import Rates

TS = "%Y-%m-%d %H:%M:%S"
# Reservations that hold a charger / a day-pass quota place. A request waiting for the administrator
# holds its place too, so two users cannot be approved for the last slot.
ACTIVE_CHARGING = ("pending_approval", "awaiting_payment", "paid", "in_progress", "completed")
ACTIVE_DAY_PASS = ("pending_approval", "awaiting_payment", "paid", "used", "no_show")
NEW_RESERVATION_STATUS = "pending_approval"  # Stage 2: every new booking waits for the administrator


class BookingError(Exception):
    """A reservation could not be created (sold out, charger taken, ...)."""


@dataclass
class Availability:
    total_spaces: int
    free_by_type: dict[str, int]
    held_for_day_pass: int
    subscriber_reserved: int
    free_for_walk_in: int

    @property
    def free_total(self) -> int:
        """Free parking spaces (EV bays are charging-only, so they are not counted)."""
        return sum(v for k, v in self.free_by_type.items() if k != "ev")

    @property
    def walk_in_open(self) -> bool:
        return self.free_for_walk_in > 0


class ParkingRepository:
    def __init__(self, db_path: Path | str, clock: Clock | None = None):
        self.db_path = Path(db_path)
        self.clock = clock or Clock()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ping(self) -> bool:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM spaces").fetchone()[0] > 0

    # ------------------------------------------------------------------ rules
    def rules(self) -> dict[str, str]:
        with self._conn() as c:
            return {r["key"]: r["value"] for r in c.execute("SELECT key, value FROM business_rules")}

    def tariff(self) -> list[tuple[int, int | None, float]]:
        with self._conn() as c:
            return [(r["from_hour"], r["to_hour"], r["price_per_hour"]) for r in c.execute(
                "SELECT from_hour, to_hour, price_per_hour FROM parking_tariff "
                "WHERE customer_type = 'non_subscriber' ORDER BY from_hour")]

    def rates(self) -> Rates:
        return Rates.from_db(self.tariff(), self.rules())

    def working_hours(self) -> list[tuple[str, str, str]]:
        with self._conn() as c:
            return [(r["day_name"], r["open_time"], r["close_time"])
                    for r in c.execute("SELECT * FROM working_hours ORDER BY day_of_week")]

    def capacity(self) -> dict[str, int]:
        with self._conn() as c:
            counts = {r[0]: r[1] for r in c.execute("SELECT space_type, COUNT(*) FROM spaces GROUP BY 1")}
            counts["chargers"] = c.execute("SELECT COUNT(*) FROM chargers").fetchone()[0]
            counts["total"] = sum(v for k, v in counts.items() if k != "chargers")
            return counts

    def capacity_by_floor(self) -> list[tuple[str, str, int]]:
        with self._conn() as c:
            return [tuple(r) for r in c.execute(
                "SELECT floor_id, space_type, COUNT(*) FROM spaces GROUP BY 1, 2 ORDER BY 1, 2")]

    # ------------------------------------------------------------ availability
    def availability_now(self) -> Availability:
        today = self.clock.today().isoformat()
        rules = self.rules()
        reserved = int(rules.get("subscriber_reserved_spaces", 50))
        with self._conn() as c:
            totals = {r[0]: r[1] for r in c.execute("SELECT space_type, COUNT(*) FROM spaces GROUP BY 1")}
            occupied = {r[0]: r[1] for r in c.execute(
                "SELECT s.space_type, COUNT(*) FROM parking_sessions p JOIN spaces s USING (space_id) "
                "WHERE p.exit_ts IS NULL GROUP BY 1")}
            held = c.execute(
                "SELECT COUNT(*) FROM day_pass_reservations WHERE pass_date = ? "
                "AND status IN ('paid', 'awaiting_payment', 'pending_approval')", (today,)).fetchone()[0]
        free = {t: totals[t] - occupied.get(t, 0) for t in totals}
        free_ev = self.free_chargers(self.clock.now(), self.clock.now() + timedelta(minutes=1))
        free["ev"] = free_ev
        walk_in = max(0, free.get("standard", 0) - held - reserved)
        return Availability(sum(totals.values()), free, held, reserved, walk_in)

    def day_passes_left(self, day: date) -> int:
        quota = int(self.rules().get("day_pass_daily_quota", 50))
        with self._conn() as c:
            sold = c.execute(
                f"SELECT COUNT(*) FROM day_pass_reservations WHERE pass_date = ? "
                f"AND status IN ({','.join('?' * len(ACTIVE_DAY_PASS))})",
                (day.isoformat(), *ACTIVE_DAY_PASS)).fetchone()[0]
        return max(0, quota - sold)

    def _busy_chargers(self, c: sqlite3.Connection, start: datetime, end: datetime) -> set[str]:
        rows = c.execute(
            f"SELECT DISTINCT charger_id FROM charging_reservations WHERE start_ts < ? AND end_ts > ? "
            f"AND status IN ({','.join('?' * len(ACTIVE_CHARGING))})",
            (end.strftime(TS), start.strftime(TS), *ACTIVE_CHARGING))
        return {r[0] for r in rows}

    def free_chargers(self, start: datetime, end: datetime) -> int:
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM chargers").fetchone()[0]
            return total - len(self._busy_chargers(c, start, end))

    def find_free_charger(self, start: datetime, end: datetime) -> str | None:
        with self._conn() as c:
            busy = self._busy_chargers(c, start, end)
            for (cid,) in c.execute("SELECT charger_id FROM chargers ORDER BY charger_id"):
                if cid not in busy:
                    return cid
        return None

    def next_free_slots(self, start: datetime, minutes: int, limit: int = 3, horizon_hours: int = 24) -> list[datetime]:
        """Nearest start times (30-minute grid) at or after `start` with a free charger."""
        out, t = [], start
        earliest = self.clock.now()
        while len(out) < limit and t < start + timedelta(hours=horizon_hours):
            if t >= earliest and self.free_chargers(t, t + timedelta(minutes=minutes)) > 0:
                out.append(t)
            t += timedelta(minutes=30)
        return out

    # ------------------------------------------------------------ subscribers
    def is_active_subscriber(self, plate: str) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT valid_until FROM subscribers WHERE car_plate = ?", (plate,)).fetchone()
        return bool(row) and row[0] >= self.clock.today().isoformat()

    # ------------------------------------------------------------ reservations
    def create_day_pass(self, name: str, surname: str, plate: str, day: date) -> dict:
        rules = self.rules()
        quota, price = int(rules["day_pass_daily_quota"]), float(rules["day_pass_price"])
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            sold = c.execute(
                f"SELECT COUNT(*) FROM day_pass_reservations WHERE pass_date = ? "
                f"AND status IN ({','.join('?' * len(ACTIVE_DAY_PASS))})",
                (day.isoformat(), *ACTIVE_DAY_PASS)).fetchone()[0]
            if sold >= quota:
                raise BookingError("sold_out")
            dup = c.execute("SELECT COUNT(*) FROM day_pass_reservations WHERE pass_date = ? AND car_plate = ? "
                            "AND status IN ('pending_approval', 'awaiting_payment', 'paid')",
                            (day.isoformat(), plate)).fetchone()[0]
            if dup:
                raise BookingError("duplicate")
            cur = c.execute(
                "INSERT INTO day_pass_reservations (name, surname, car_plate, pass_date, entry_ts, price_usd, "
                "status, created_at) VALUES (?, ?, ?, ?, NULL, ?, ?, ?)",
                (name, surname, plate, day.isoformat(), price, NEW_RESERVATION_STATUS, self.clock.now().strftime(TS)))
            return {"kind": "day_pass", "id": cur.lastrowid, "price_usd": price, "status": NEW_RESERVATION_STATUS}

    def create_charging(self, name: str, surname: str, plate: str, start: datetime, blocks: int,
                        after_charge_action: str) -> dict:
        rates = self.rates()
        if not 1 <= blocks <= rates.charge_max_blocks:
            raise BookingError("too_long")
        end = start + timedelta(minutes=blocks * rates.charge_block_min)
        is_sub = self.is_active_subscriber(plate)
        price = blocks * rates.charge_price_per_block * (rates.subscriber_charge_discount if is_sub else 1.0)
        if after_charge_action == "valet":
            price += rates.valet_fee
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            busy = self._busy_chargers(c, start, end)
            charger = next((cid for (cid,) in c.execute("SELECT charger_id FROM chargers ORDER BY charger_id")
                            if cid not in busy), None)
            if charger is None:
                raise BookingError("no_charger")
            cur = c.execute(
                "INSERT INTO charging_reservations (name, surname, car_plate, charger_id, start_ts, end_ts, blocks, "
                "after_charge_action, is_subscriber, price_usd, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, surname, plate, charger, start.strftime(TS), end.strftime(TS), blocks, after_charge_action,
                 int(is_sub), price, NEW_RESERVATION_STATUS, self.clock.now().strftime(TS)))
            space = c.execute("SELECT space_id FROM chargers WHERE charger_id = ?", (charger,)).fetchone()[0]
            return {"kind": "charging", "id": cur.lastrowid, "charger_id": charger, "space_id": space,
                    "price_usd": price, "status": NEW_RESERVATION_STATUS, "end": end}

    _TABLES = {"day_pass": "day_pass_reservations", "charging": "charging_reservations"}

    def get_reservation(self, kind: str, rid: int) -> dict | None:
        table = self._TABLES.get(kind)
        if not table:
            return None
        with self._conn() as c:
            row = c.execute(f"SELECT * FROM {table} WHERE reservation_id = ?", (rid,)).fetchone()
        return dict(row) if row else None

    def mark_paid(self, kind: str, rid: int) -> bool:
        table = self._TABLES.get(kind)
        if not table:
            return False
        with self._conn() as c:
            cur = c.execute(f"UPDATE {table} SET status = 'paid' WHERE reservation_id = ? "
                            "AND status = 'awaiting_payment'", (rid,))
            return cur.rowcount == 1

    def plate_history(self, plate: str) -> dict[str, int]:
        """Earlier reservations of a plate by outcome (for the administrator's request e-mail)."""
        out: dict[str, int] = {}
        with self._conn() as c:
            for table in self._TABLES.values():
                for status, n in c.execute(f"SELECT status, COUNT(*) FROM {table} WHERE car_plate = ? GROUP BY 1",
                                           (plate,)):
                    out[status] = out.get(status, 0) + n
        return out
