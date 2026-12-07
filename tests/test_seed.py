import sqlite3

from parkwise.db import seed
from tests.conftest import NOW


def _q(path, sql):
    with sqlite3.connect(path) as c:
        return c.execute(sql).fetchall()


def test_capacity_and_layout(seeded_db):
    assert dict(_q(seeded_db, "SELECT space_type, COUNT(*) FROM spaces GROUP BY 1")) == {
        "standard": 536, "disabled": 24, "long": 20, "ev": 20}
    assert {c for (c,) in _q(seeded_db, "SELECT COUNT(*) FROM spaces GROUP BY floor_id")} == {150}
    assert _q(seeded_db, "SELECT COUNT(*) FROM chargers")[0][0] == 20
    assert _q(seeded_db, "SELECT COUNT(*) FROM subscribers")[0][0] == 250


def test_business_rules_hold_in_generated_data(seeded_db):
    over_quota = _q(seeded_db, "SELECT pass_date FROM day_pass_reservations WHERE status != 'cancelled' "
                               "GROUP BY 1 HAVING COUNT(*) > 50")
    assert over_quota == []
    overlaps = _q(seeded_db, """SELECT COUNT(*) FROM charging_reservations a JOIN charging_reservations b
        ON a.charger_id = b.charger_id AND a.reservation_id < b.reservation_id
        AND a.start_ts < b.end_ts AND b.start_ts < a.end_ts
        WHERE a.status != 'cancelled' AND b.status != 'cancelled'""")[0][0]
    assert overlaps == 0
    assert _q(seeded_db, "SELECT COUNT(DISTINCT space_id) = COUNT(*) FROM parking_sessions")[0][0] == 1


def test_generation_is_reproducible(tmp_path, seeded_db):
    other = tmp_path / "again.db"
    seed.build(other, NOW, seed=42, verbose=False)
    a = list(sqlite3.connect(seeded_db).iterdump())
    b = list(sqlite3.connect(other).iterdump())
    assert a == b
