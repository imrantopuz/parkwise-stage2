import sqlite3

from parkwise.db import seed
from parkwise.db.migrations import migrate, needs_status_upgrade
from tests.conftest import NOW


def _stage1_db(path):
    """A database with the Stage 1 schema (no pending_approval / refused, no approval tables)."""
    old = seed.SCHEMA.replace("'pending_approval', ", "").replace(", 'refused'", "").replace(
        "\n                          'no_show', 'refused'", "\n                          'no_show'")
    conn = sqlite3.connect(path)
    conn.executescript(old)
    conn.execute("INSERT INTO day_pass_reservations VALUES (1, 'A', 'B', '34 ABC 123', '2026-11-20', NULL, 45, "
                 "'paid', '2026-11-10 10:00:00')")
    conn.commit()
    conn.close()


def test_stage1_database_is_upgraded_in_place_and_keeps_its_data(tmp_path):
    path = tmp_path / "old.db"
    _stage1_db(path)
    with sqlite3.connect(path) as c:
        assert needs_status_upgrade(c, "day_pass_reservations")
    changes = migrate(path)
    assert any("day_pass_reservations" in ch for ch in changes) and "approval_requests: created" in changes
    with sqlite3.connect(path) as c:
        assert c.execute("SELECT status FROM day_pass_reservations WHERE reservation_id = 1").fetchone() == ("paid",)
        c.execute("INSERT INTO day_pass_reservations VALUES (2, 'A', 'B', '34 ABC 124', '2026-11-21', NULL, 45, "
                  "'pending_approval', '2026-11-10 10:00:00')")  # new status accepted
        indexes = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert {"idx_day_pass_date", "idx_charging_charger_time", "idx_notifications_session"} <= indexes


def test_migration_is_idempotent_and_new_databases_need_nothing(tmp_path):
    path = tmp_path / "new.db"
    seed.build(path, NOW, verbose=False)
    assert migrate(path) == []
    old = tmp_path / "old.db"
    _stage1_db(old)
    assert migrate(old) and migrate(old) == []
