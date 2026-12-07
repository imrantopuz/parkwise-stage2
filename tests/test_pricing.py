import pytest

from parkwise.pricing import (
    billed_hours,
    build_quote,
    charging_price,
    day_pass_total,
    overstay_penalty,
    parking_price,
)


@pytest.mark.parametrize("minutes, expected", [
    (0, 0), (1, 5), (45, 5), (60, 5), (61, 9), (120, 9), (130, 12), (180, 12), (240, 15), (300, 18),
    (480, 27), (600, 33), (1440, 75),
])
def test_hourly_price_every_started_hour_counts(minutes, expected):
    assert parking_price(minutes) == expected


def test_billed_hours_has_no_grace_period():
    assert billed_hours(60) == 1
    assert billed_hours(60.5) == 2
    assert billed_hours(130) == 3


def test_charging_penalty_and_day_pass():
    assert charging_price(2, is_subscriber=False) == 20
    assert charging_price(2, is_subscriber=True) == 10
    assert overstay_penalty(10) == 20
    assert overstay_penalty(40) == 40  # two started 30-minute blocks
    assert day_pass_total(20 * 60) == 45
    assert day_pass_total(26 * 60) == 54  # hourly tariff restarts after 24 h: 45 + 5 + 4


@pytest.mark.parametrize("kwargs, total", [
    (dict(total_min=130), 12),
    (dict(charging_min=60), 20),
    (dict(total_min=200, charging_min=60), 32),                    # 3h20 incl. 1 h charging
    (dict(parking_min=210, charging_min=30, valet=True), 35),     # 10 + 10 + 15
    (dict(charging_min=60, overstay_min=40), 60),                 # penalty replaces parking
    (dict(charging_min=30, overstay_min=10, is_subscriber=True), 25),
    (dict(total_min=300, is_subscriber=True), 0),                 # parking included in subscription
])
def test_quote_combinations(kwargs, total):
    assert build_quote(**kwargs).total == total


def test_compare_recommends_cheaper_option():
    q = build_quote(total_min=20 * 60, compare=True)
    assert "day pass is cheaper" in q.recommendation
    q = build_quote(total_min=3 * 60, compare=True)
    assert "Hourly parking is cheaper" in q.recommendation


def test_charging_is_capped_at_maximum_with_note():
    q = build_quote(charging_min=90)
    assert q.total == 20
    assert any("limited to 60 minutes" in n for n in q.notes)
