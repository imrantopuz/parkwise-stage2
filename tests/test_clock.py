from datetime import datetime, timedelta

from parkwise.clock import Clock


def test_frozen_clock_drops_seconds():
    c = Clock(datetime(2026, 11, 16, 12, 0, 45))
    assert c.now() == datetime(2026, 11, 16, 12, 0)
    assert c.today().isoformat() == "2026-11-16"


def test_real_clock_follows_system_time():
    c = Clock()
    assert c.fixed is None
    assert abs(c.now() - datetime.now()) < timedelta(minutes=2)
    assert c.now().second == 0 and c.now().microsecond == 0
