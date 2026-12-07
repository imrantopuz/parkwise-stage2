#!/usr/bin/env python3
"""
Generate the synthetic SQLite database for the ParkWise Central parking chatbot.

Everything here is fake: people come from Faker (tr_TR locale) and number plates are
random Turkish-format plates. Running with the same --seed and --now gives identical
data, which keeps evaluation results reproducible.

Usage:
    python -m parkwise.db.seed                                   # data/parking.db, now = current time
    python -m parkwise.db.seed --now 2026-11-16T12:00 --seed 42 --db data/parking.db
"""
from __future__ import annotations

import argparse
import math
import random
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path

from faker import Faker

from parkwise.db.migrations import HITL_SCHEMA

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE floors (
    floor_id        TEXT PRIMARY KEY,                 -- P0..P3
    name            TEXT NOT NULL,
    level           INTEGER NOT NULL,
    height_limit_m  REAL NOT NULL
);

CREATE TABLE spaces (
    space_id    TEXT PRIMARY KEY,                     -- e.g. P2-C20
    floor_id    TEXT NOT NULL REFERENCES floors(floor_id),
    zone        TEXT NOT NULL,
    number      INTEGER NOT NULL,
    space_type  TEXT NOT NULL CHECK (space_type IN ('standard', 'disabled', 'long', 'ev'))
);

CREATE TABLE chargers (
    charger_id      TEXT PRIMARY KEY,                 -- CH01..CH20
    space_id        TEXT NOT NULL UNIQUE REFERENCES spaces(space_id),
    power_kw        REAL NOT NULL,
    connector_type  TEXT NOT NULL
);

-- Marginal hourly rates. Billed hours = ceil(minutes / 60); every billed hour n
-- costs the rate of the row where from_hour <= n <= to_hour (to_hour NULL = no end).
CREATE TABLE parking_tariff (
    customer_type   TEXT NOT NULL,
    from_hour       INTEGER NOT NULL,
    to_hour         INTEGER,
    price_per_hour  REAL NOT NULL,
    currency        TEXT NOT NULL DEFAULT 'USD',
    PRIMARY KEY (customer_type, from_hour)
);

CREATE TABLE business_rules (
    key          TEXT PRIMARY KEY,
    value        TEXT NOT NULL,
    description  TEXT NOT NULL
);

CREATE TABLE working_hours (
    day_of_week  INTEGER PRIMARY KEY CHECK (day_of_week BETWEEN 0 AND 6),   -- 0 = Monday
    day_name     TEXT NOT NULL,
    open_time    TEXT NOT NULL,
    close_time   TEXT NOT NULL
);

CREATE TABLE subscribers (
    subscriber_id  INTEGER PRIMARY KEY,
    name           TEXT NOT NULL,
    surname        TEXT NOT NULL,
    car_plate      TEXT NOT NULL UNIQUE,
    plan           TEXT NOT NULL,
    valid_until    DATE NOT NULL
);

CREATE TABLE day_pass_reservations (
    reservation_id  INTEGER PRIMARY KEY,
    name            TEXT NOT NULL,
    surname         TEXT NOT NULL,
    car_plate       TEXT NOT NULL,
    pass_date       DATE NOT NULL,
    entry_ts        TIMESTAMP,                        -- set when the car enters; 24 h run from here
    price_usd       REAL NOT NULL,
    status          TEXT NOT NULL CHECK (status IN
                    ('pending_approval', 'awaiting_payment', 'paid', 'used', 'cancelled', 'no_show', 'refused')),
    created_at      TIMESTAMP NOT NULL
);

CREATE TABLE charging_reservations (
    reservation_id       INTEGER PRIMARY KEY,
    name                 TEXT NOT NULL,
    surname              TEXT NOT NULL,
    car_plate            TEXT NOT NULL,
    charger_id           TEXT NOT NULL REFERENCES chargers(charger_id),
    start_ts             TIMESTAMP NOT NULL,
    end_ts               TIMESTAMP NOT NULL,
    blocks               INTEGER NOT NULL CHECK (blocks IN (1, 2)),
    after_charge_action  TEXT NOT NULL CHECK (after_charge_action IN ('exit', 'self_move', 'valet')),
    is_subscriber        INTEGER NOT NULL CHECK (is_subscriber IN (0, 1)),
    price_usd            REAL NOT NULL,              -- charging (+ valet), paid in advance
    overstay_min         INTEGER NOT NULL DEFAULT 0,
    penalty_usd          REAL NOT NULL DEFAULT 0,
    status               TEXT NOT NULL CHECK (status IN
                         ('pending_approval', 'awaiting_payment', 'paid', 'in_progress', 'completed', 'cancelled',
                          'no_show', 'refused')),
    created_at           TIMESTAMP NOT NULL
);

-- Cars currently inside (exit_ts IS NULL). Drives "how many spaces are free right now".
CREATE TABLE parking_sessions (
    session_id     INTEGER PRIMARY KEY,
    car_plate      TEXT NOT NULL,
    space_id       TEXT NOT NULL REFERENCES spaces(space_id),
    customer_type  TEXT NOT NULL CHECK (customer_type IN ('subscriber', 'non_subscriber', 'day_pass')),
    day_pass_id    INTEGER REFERENCES day_pass_reservations(reservation_id),
    charging_id    INTEGER REFERENCES charging_reservations(reservation_id),
    entry_ts       TIMESTAMP NOT NULL,
    exit_ts        TIMESTAMP
);

CREATE INDEX idx_charging_charger_time ON charging_reservations (charger_id, start_ts, end_ts);
CREATE INDEX idx_day_pass_date ON day_pass_reservations (pass_date, status);
CREATE INDEX idx_sessions_open ON parking_sessions (exit_ts, space_id);
"""

# --------------------------------------------------------------------------- #
# Static configuration (the business rules agreed for Stage 1)
# --------------------------------------------------------------------------- #
FLOORS = [
    ("P0", "Ground floor", 0, 3.5),
    ("P1", "Level 1", 1, 2.1),
    ("P2", "Level 2", 2, 2.1),
    ("P3", "Level 3", 3, 2.1),
]

# (zone, space_type, count) per floor -> 150 spaces per floor, 600 in total
LAYOUT = {
    "P0": [("L", "long", 20), ("E", "ev", 20), ("D", "disabled", 6),
           ("A", "standard", 52), ("B", "standard", 52)],
    "P1": [("D", "disabled", 6), ("A", "standard", 48), ("B", "standard", 48), ("C", "standard", 48)],
    "P2": [("D", "disabled", 6), ("A", "standard", 48), ("B", "standard", 48), ("C", "standard", 48)],
    "P3": [("D", "disabled", 6), ("A", "standard", 48), ("B", "standard", 48), ("C", "standard", 48)],
}

TARIFF = [  # customer_type, from_hour, to_hour, price_per_hour
    ("non_subscriber", 1, 1, 5.0),
    ("non_subscriber", 2, 2, 4.0),
    ("non_subscriber", 3, None, 3.0),
]

BUSINESS_RULES = [
    ("total_capacity", "600", "Total number of spaces"),
    ("subscriber_count_target", "250", "Number of subscribers in the synthetic data"),
    ("subscriber_reserved_spaces", "50", "Standard spaces always held for subscribers; walk-ins refused below this"),
    ("day_pass_price", "45", "Day pass price in USD (non-subscribers only)"),
    ("day_pass_hours", "24", "Day pass validity in hours, counted from entry"),
    ("day_pass_daily_quota", "50", "Maximum non-cancelled day passes per date"),
    ("day_pass_after_24h", "hourly_restart", "After 24 h the hourly tariff applies from hour 1"),
    ("day_pass_cancel_deadline", "end_of_day_minus_2",
     "Full refund if cancelled by 23:59 two days before pass_date"),
    ("charge_block_min", "30", "Charging is booked in 30-minute blocks"),
    ("charge_max_blocks", "2", "Maximum blocks per charging booking (1 hour)"),
    ("charge_price_per_block", "10", "Charging price per block in USD"),
    ("subscriber_charge_discount", "0.5", "Subscribers pay this fraction of the charging price"),
    ("valet_fee", "10", "Valet fee in USD per use"),
    ("overstay_block_min", "30", "Overstay is billed per started 30 minutes"),
    ("overstay_penalty_per_block", "20", "Overstay penalty in USD per started block (replaces parking fee)"),
    ("charge_cancel_hours_before", "2", "Full refund if a charging slot is cancelled >= 2 h before start"),
    ("charge_no_show_grace_min", "15", "Slot released if car has not arrived 15 min after start; no refund"),
    ("charging_billed_as_parking", "false", "Time on a charger is not billed as parking"),
    ("day_pass_booking_horizon_days", "60", "Day passes can be booked up to this many days ahead"),
    ("charging_booking_horizon_days", "14", "Charging slots can be booked up to this many days ahead"),
    ("currency", "USD", "Currency for all prices"),
]

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Turkish plates: 2-digit province code (01-81), 1-3 letters, 2-4 digits. Q, W, X are not used.
PLATE_LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class PlateFactory:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.used: set[str] = set()

    def new(self) -> str:
        while True:
            province = self.rng.randint(1, 81)
            n_letters = self.rng.choice([1, 2, 2, 3, 3])
            letters = "".join(self.rng.choice(PLATE_LETTERS) for _ in range(n_letters))
            n_digits = {1: 4, 2: self.rng.choice([3, 4]), 3: self.rng.choice([2, 3])}[n_letters]
            digits = str(self.rng.randint(10 ** (n_digits - 1), 10 ** n_digits - 1))
            plate = f"{province:02d} {letters} {digits}"
            if plate not in self.used:
                self.used.add(plate)
                return plate


def ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def parking_price(minutes: int) -> float:
    """Total non-subscriber hourly price for a stay (every started hour counts)."""
    hours = math.ceil(minutes / 60) if minutes > 0 else 0
    total = 0.0
    for h in range(1, hours + 1):
        total += 5.0 if h == 1 else 4.0 if h == 2 else 3.0
    return total


def next_saturday(d: date) -> date:
    days = (5 - d.weekday()) % 7
    return d + timedelta(days=days or 7)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
def seed_static(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    conn.executemany("INSERT INTO floors VALUES (?, ?, ?, ?)", FLOORS)
    spaces = []
    for floor_id, zones in LAYOUT.items():
        for zone, space_type, count in zones:
            for n in range(1, count + 1):
                spaces.append((f"{floor_id}-{zone}{n:02d}", floor_id, zone, n, space_type))
    conn.executemany("INSERT INTO spaces VALUES (?, ?, ?, ?, ?)", spaces)

    ev_spaces = [s[0] for s in spaces if s[4] == "ev"]
    chargers = [(f"CH{i:02d}", sid, 22.0, "Type 2") for i, sid in enumerate(ev_spaces, start=1)]
    conn.executemany("INSERT INTO chargers VALUES (?, ?, ?, ?)", chargers)

    conn.executemany(
        "INSERT INTO parking_tariff (customer_type, from_hour, to_hour, price_per_hour) VALUES (?, ?, ?, ?)",
        TARIFF,
    )
    conn.executemany("INSERT INTO business_rules VALUES (?, ?, ?)", BUSINESS_RULES)
    conn.executemany(
        "INSERT INTO working_hours VALUES (?, ?, ?, ?)",
        [(i, DAY_NAMES[i], "00:00", "24:00") for i in range(7)],
    )
    return [(c[0], c[1]) for c in chargers]


def seed_subscribers(conn, rng, fake, plates, today, n=250):
    rows = []
    for i in range(1, n + 1):
        # ~4% recently expired, so "expired subscriber" is a testable edge case
        valid_until = today - timedelta(days=rng.randint(1, 20)) if rng.random() < 0.04 \
            else today + timedelta(days=rng.randint(5, 60))
        rows.append((i, fake.first_name(), fake.last_name(), plates.new(), "monthly", valid_until.isoformat()))
    conn.executemany("INSERT INTO subscribers VALUES (?, ?, ?, ?, ?, ?)", rows)
    return [r for r in rows if r[5] >= today.isoformat()]  # active subscribers


def seed_day_passes(conn, rng, fake, plates, today, now, quota=50, price=45.0):
    rows = []
    sold_out = next_saturday(today)
    rid = 0
    for offset in range(-7, 15):
        d = today + timedelta(days=offset)
        if d == sold_out:
            n_active = quota                                   # makes "next Saturday" sold out
        elif offset < 0:
            n_active = rng.randint(30, quota)
        elif offset == 0:
            n_active = rng.randint(35, 48)
        elif offset <= 3:
            n_active = rng.randint(25, 45)
        else:
            n_active = rng.randint(5, 30)
        n_cancelled = rng.randint(0, 4)

        for i in range(n_active + n_cancelled):
            rid += 1
            cancelled = i >= n_active
            created = datetime.combine(d, time()) - timedelta(days=rng.randint(2, 20), minutes=rng.randint(0, 1439))
            created = min(created, now - timedelta(minutes=rng.randint(5, 600)))
            entry = None
            if cancelled:
                status = "cancelled"
            elif offset < 0:
                status = "no_show" if rng.random() < 0.06 else "used"
            elif offset == 0:
                status = "used" if rng.random() < 0.7 else "paid"
            else:
                status = "awaiting_payment" if rng.random() < 0.08 else "paid"

            if status == "used":
                day_start = datetime.combine(d, time())
                latest = min(day_start + timedelta(hours=23, minutes=59), now - timedelta(minutes=1))
                span = max(1, int((latest - day_start).total_seconds() // 60))
                entry = day_start + timedelta(minutes=rng.randint(0, span))

            rows.append((rid, fake.first_name(), fake.last_name(), plates.new(), d.isoformat(),
                         ts(entry) if entry else None, price, status, ts(created)))
    conn.executemany("INSERT INTO day_pass_reservations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return rows


def seed_charging(conn, rng, fake, plates, chargers, active_subs, today, now):
    rows = []
    rid = 0
    block = timedelta(minutes=30)
    for offset in range(-2, 8):
        d = today + timedelta(days=offset)
        for charger_id, _space in chargers:
            t = datetime.combine(d, time(6, 0))
            day_end = datetime.combine(d, time(23, 0))
            while t < day_end:
                p = 0.35 if 8 <= t.hour < 20 else 0.12
                if offset > 1:
                    p *= 0.6                                    # fewer bookings far in the future
                if rng.random() >= p:
                    t += block
                    continue
                blocks = rng.choice([1, 2, 2])
                start, end = t, t + blocks * block
                is_sub = rng.random() < 0.3 and bool(active_subs)
                if is_sub:
                    sub = rng.choice(active_subs)
                    name, surname, plate = sub[1], sub[2], sub[3]
                else:
                    name, surname, plate = fake.first_name(), fake.last_name(), plates.new()
                action = rng.choices(["exit", "self_move", "valet"], weights=[50, 30, 20])[0]
                price = blocks * 10.0 * (0.5 if is_sub else 1.0) + (10.0 if action == "valet" else 0.0)

                overstay, penalty = 0, 0.0
                if end <= now:
                    status = rng.choices(["completed", "no_show", "cancelled"], weights=[85, 7, 8])[0]
                    if status == "completed" and action != "valet" and rng.random() < 0.1:
                        overstay = rng.randint(5, 75)
                        penalty = 20.0 * math.ceil(overstay / 30)
                elif start <= now < end:
                    status = "in_progress"
                else:
                    status = rng.choices(["paid", "awaiting_payment", "cancelled"], weights=[85, 7, 8])[0]

                created = min(start - timedelta(hours=rng.randint(3, 72)), now - timedelta(minutes=rng.randint(5, 300)))
                rid += 1
                rows.append((rid, name, surname, plate, charger_id, ts(start), ts(end), blocks, action,
                             int(is_sub), price, overstay, penalty, status, ts(created)))
                t = end
    conn.executemany(
        "INSERT INTO charging_reservations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
    )
    return rows


def seed_occupancy(conn, rng, plates, active_subs, day_passes, charging, chargers, today, now):
    """Snapshot of cars inside the car park at `now` (all sessions open)."""
    spaces = conn.execute("SELECT space_id, space_type FROM spaces").fetchall()
    free = {t: [s for s, st in spaces if st == t] for t in ("standard", "disabled", "long", "ev")}
    for lst in free.values():
        rng.shuffle(lst)
    charger_space = dict(chargers)
    sessions = []
    inside: set[str] = set()

    def add(plate, space, ctype, entry, dp_id=None, ch_id=None):
        inside.add(plate)
        sessions.append((None, plate, space, ctype, dp_id, ch_id, ts(entry), None))

    # 1. Cars charging right now occupy their EV bay
    for r in charging:
        if r[13] == "in_progress":
            start = datetime.strptime(r[5], "%Y-%m-%d %H:%M:%S")
            space = charger_space[r[4]]
            free["ev"].remove(space)
            add(r[3], space, "subscriber" if r[9] else "non_subscriber",
                start - timedelta(minutes=rng.randint(0, 10)), ch_id=r[0])

    # 2. Day-pass holders inside (entered within the last 24 h)
    for r in day_passes:
        if r[7] == "used" and r[5]:
            entry = datetime.strptime(r[5], "%Y-%m-%d %H:%M:%S")
            still_inside = entry + timedelta(hours=24) > now and (r[4] == today.isoformat() or rng.random() < 0.4)
            if still_inside and free["standard"]:
                add(r[3], free["standard"].pop(), "day_pass", entry, dp_id=r[0])

    # 3. Subscribers inside
    for sub in rng.sample(active_subs, k=min(len(active_subs), rng.randint(100, 140))):
        if sub[3] in inside:
            continue
        pool = "disabled" if rng.random() < 0.03 and free["disabled"] else "standard"
        add(sub[3], free[pool].pop(), "subscriber", now - timedelta(minutes=rng.randint(10, 12 * 60)))

    # 4. Walk-in non-subscribers, keeping the access rule consistent:
    #    free_standard - held_for_day_pass - 50 must stay >= 0
    held = sum(1 for r in day_passes if r[4] == today.isoformat() and r[7] == "paid")
    walk_in_room = len(free["standard"]) - held - 50
    n_walk_in = max(0, walk_in_room - rng.randint(15, 70))
    for _ in range(n_walk_in):
        add(plates.new(), free["standard"].pop(), "non_subscriber",
            now - timedelta(minutes=rng.randint(5, 9 * 60)))
    for pool, lo, hi in (("disabled", 8, 15), ("long", 5, 12)):
        for _ in range(min(len(free[pool]), rng.randint(lo, hi))):
            add(plates.new(), free[pool].pop(), "non_subscriber",
                now - timedelta(minutes=rng.randint(5, 9 * 60)))

    conn.executemany("INSERT INTO parking_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", sessions)
    return len(sessions)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build(db_path: Path, now: datetime, seed: int = 42, verbose: bool = True) -> None:
    rng = random.Random(seed)
    Faker.seed(seed)
    fake = Faker("tr_TR")
    plates = PlateFactory(rng)
    today = now.date()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.executescript(HITL_SCHEMA)

    chargers = seed_static(conn)
    active_subs = seed_subscribers(conn, rng, fake, plates, today)
    day_passes = seed_day_passes(conn, rng, fake, plates, today, now)
    charging = seed_charging(conn, rng, fake, plates, chargers, active_subs, today, now)
    n_inside = seed_occupancy(conn, rng, plates, active_subs, day_passes, charging, chargers, today, now)
    conn.execute("INSERT INTO business_rules VALUES ('data_generated_at', ?, 'Reference now used by seed.py')",
                 (ts(now),))
    conn.commit()

    if not verbose:
        conn.close()
        return
    print(f"Created {db_path} (now = {ts(now)}, seed = {seed})")
    for table in ("spaces", "chargers", "subscribers", "day_pass_reservations",
                  "charging_reservations", "parking_sessions"):
        print(f"  {table:24s} {conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:>5}")
    print(f"  cars inside now          {n_inside:>5}")
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=Path("data/parking.db"))
    parser.add_argument("--now", type=lambda s: datetime.fromisoformat(s), default=None,
                        help="Reference 'now' (ISO format). Defaults to the current time.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    now = (args.now or datetime.now()).replace(second=0, microsecond=0)
    build(args.db, now, args.seed)


if __name__ == "__main__":
    main()
