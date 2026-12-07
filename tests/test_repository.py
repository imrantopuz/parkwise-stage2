import sqlite3
from datetime import date, datetime, timedelta

import pytest

from parkwise.db.repository import BookingError


def test_rates_come_from_database(repo):
    rates = repo.rates()
    assert [r.price_per_hour for r in rates.tariff] == [5.0, 4.0, 3.0]
    assert rates.day_pass_price == 45 and rates.valet_fee == 10 and rates.overstay_penalty_per_block == 20
    assert repo.capacity()["total"] == 600


def test_walk_in_rule_keeps_subscriber_buffer(repo):
    a = repo.availability_now()
    assert a.free_for_walk_in == max(0, a.free_by_type["standard"] - a.held_for_day_pass - 50)
    assert a.free_total == sum(v for k, v in a.free_by_type.items() if k != "ev")


def test_day_pass_quota_is_enforced(repo):
    sold_out = date(2026, 11, 21)  # the seed sells out the next Saturday
    assert repo.day_passes_left(sold_out) == 0
    with pytest.raises(BookingError, match="sold_out"):
        repo.create_day_pass("Ali", "Veli", "34 ABC 123", sold_out)
    before = repo.day_passes_left(date(2026, 11, 25))
    res = repo.create_day_pass("Ali", "Veli", "34 ABC 123", date(2026, 11, 25))
    assert res["status"] == "pending_approval" and res["price_usd"] == 45
    assert repo.day_passes_left(date(2026, 11, 25)) == before - 1


def test_charging_booking_never_double_books(repo):
    start = datetime(2026, 11, 20, 3, 0)  # quiet night slot
    free = repo.free_chargers(start, start + timedelta(minutes=30))
    ids = {repo.create_charging("A", "B", "34 ABC 123", start, 1, "exit")["charger_id"] for _ in range(free)}
    assert len(ids) == free
    assert repo.free_chargers(start, start + timedelta(minutes=30)) == 0
    with pytest.raises(BookingError, match="no_charger"):
        repo.create_charging("A", "B", "34 ABC 123", start, 1, "exit")


def test_subscriber_discount_and_payment(repo):
    with sqlite3.connect(repo.db_path) as c:
        plate = c.execute("SELECT car_plate FROM subscribers WHERE valid_until >= '2026-11-16' LIMIT 1").fetchone()[0]
    assert repo.is_active_subscriber(plate)
    res = repo.create_charging("S", "U", plate, datetime(2026, 11, 20, 4, 0), 2, "valet")
    assert res["price_usd"] == 2 * 10 * 0.5 + 10
    assert repo.mark_paid("charging", res["id"]) is False  # not before the administrator approves
    with sqlite3.connect(repo.db_path) as c:
        c.execute("UPDATE charging_reservations SET status = 'awaiting_payment' WHERE reservation_id = ?", (res["id"],))
    assert repo.mark_paid("charging", res["id"]) is True
    assert repo.get_reservation("charging", res["id"])["status"] == "paid"
    assert repo.mark_paid("charging", res["id"]) is False  # only once
