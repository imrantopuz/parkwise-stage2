from datetime import date, datetime, timedelta

from parkwise.hitl.store import ApprovalStore
from tests.conftest import book_day_pass


def test_request_is_stored_with_its_reservation(repo):
    store = ApprovalStore(repo)
    res, req = book_day_pass(repo)
    store.create(req, "hash")
    got = store.get(req.reference.lower())
    assert got["status"] == "pending" and got["session_id"] == "chat-1"
    assert got["reservation"]["status"] == "pending_approval" and got["reservation"]["car_plate"] == "34 KLM 482"
    assert [r["reference"] for r in store.list("pending")] == [req.reference]


def test_decision_applies_once_and_updates_the_reservation(repo):
    store = ApprovalStore(repo)
    _, req = book_day_pass(repo)
    store.create(req, "hash")
    first = store.decide(req.reference, "approve", None, "api")
    assert first["status"] == "approved" and first["reservation"]["status"] == "awaiting_payment"
    assert store.decide(req.reference, "refuse", "too late", "api") is None  # already decided
    assert store.get(req.reference)["status"] == "approved"


def test_refusal_releases_the_day_pass_place(repo):
    store = ApprovalStore(repo)
    day = date(2026, 11, 19)
    before = repo.day_passes_left(day)
    _, req = book_day_pass(repo, day=day.isoformat())
    store.create(req, "hash")
    assert repo.day_passes_left(day) == before - 1  # held while waiting
    assert store.decide(req.reference, "refuse", "event", "api")["reservation"]["status"] == "refused"
    assert repo.day_passes_left(day) == before


def test_notifications_are_delivered_once_in_order(repo):
    store = ApprovalStore(repo)
    store.notify("s1", "DP-000001", "first")
    store.notify("s1", "DP-000002", "second")
    store.notify("s2", "DP-000003", "other session")
    assert [n["message"] for n in store.pop_notifications("s1")] == ["first", "second"]
    assert store.pop_notifications("s1") == []
    assert len(store.pop_notifications("s2")) == 1


def test_stale_requests_are_found_by_real_time(repo):
    now = [datetime(2026, 12, 1, 10, 0)]
    store = ApprovalStore(repo, now=lambda: now[0])
    _, req = book_day_pass(repo)
    store.create(req, "hash")
    assert store.stale(60) == []
    now[0] += timedelta(minutes=61)
    assert store.stale(60) == [req.reference]
