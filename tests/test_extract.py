from datetime import date, time

import pytest

from parkwise.extract import (
    find_durations,
    find_plates,
    mentions_subscriber,
    parse_after_charge_action,
    parse_date,
    parse_name,
    parse_plate,
    parse_time,
    parse_time_range,
    parse_yes_no,
)

TODAY = date(2026, 11, 16)  # Monday


@pytest.mark.parametrize("text, minutes", [
    ("2 hours and 10 minutes", 130), ("2h10m", 130), ("45 minutes", 45), ("3.5 hours", 210),
    ("an hour", 60), ("half an hour", 30), ("1 hour and a half", 90), ("a day", 1440), ("90-minute slot", 90),
])
def test_duration_values(text, minutes):
    assert find_durations(text)[0].minutes == minutes


def test_duration_ignores_false_friends():
    assert find_durations("I am here") == []
    assert find_durations("How much is a day pass?") == []


def test_duration_roles():
    roles = {d.minutes: d.role for d in find_durations(
        "I stay 3 hours 20 minutes in total, including 1 hour of charging")}
    assert roles == {200: "total", 60: "charging"}
    roles = {d.minutes: d.role for d in find_durations("I charged for 1 hour and came back 40 minutes late")}
    assert roles == {60: "charging", 40: "overstay"}


@pytest.mark.parametrize("text, expected", [
    ("tomorrow", date(2026, 11, 17)), ("day after tomorrow", date(2026, 11, 18)), ("2026-11-20", date(2026, 11, 20)),
    ("20/11/2026", date(2026, 11, 20)), ("on 20 November", date(2026, 11, 20)), ("Nov 21st", date(2026, 11, 21)),
    ("next Saturday", date(2026, 11, 21)), ("monday", date(2026, 11, 16)), ("next monday", date(2026, 11, 23)),
    ("in 3 days", date(2026, 11, 19)), ("yesterday", date(2026, 11, 15)), ("no date here", None),
])
def test_parse_date(text, expected):
    assert parse_date(text, TODAY) == expected


def test_parse_times_and_ranges():
    assert parse_time("at 14:00") == time(14, 0)
    assert parse_time("2:30 pm please") == time(14, 30)
    assert parse_time("at 9") == time(9, 0)
    assert parse_time("for 3 hours") is None
    assert parse_time_range("from 10:00 to 11:00") == (time(10), time(11))
    assert parse_time_range("between 9 and 10am") == (time(9), time(10))


def test_plates_are_validated():
    assert parse_plate("my plate is 34 abc 123") == "34 ABC 123"
    assert parse_plate("06KL4521") == "06 KL 4521"
    assert parse_plate("ABC 12") is None
    assert parse_plate("99 AB 123") is None  # province codes stop at 81
    assert find_plates("choose 30 or 60 minutes") == []


def test_names_yes_no_actions_and_subscriber():
    assert parse_name("Ali Veli", awaiting=True) == ("Ali", "Veli")
    assert parse_name("my name is Ayşe Nur Demir", awaiting=False) == ("Ayşe Nur", "Demir")
    assert parse_name("next saturday", awaiting=True) is None
    assert parse_name("Ali Veli", awaiting=False) is None
    assert parse_yes_no("Yes please") is True and parse_yes_no("no thanks") is False and parse_yes_no("hmm") is None
    assert parse_after_charge_action("I'll move it myself", awaiting=True) == "self_move"
    assert parse_after_charge_action("3", awaiting=True) == "valet"
    assert mentions_subscriber("I'm not a subscriber") is False
    assert mentions_subscriber("as a subscriber, what do I pay") is True
