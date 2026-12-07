import pytest

from parkwise.graph.router import booking_type, classify, wants_booking


@pytest.mark.parametrize("text, intent", [
    ("Book me a charger for Friday", "booking"),
    ("I'd like to reserve a day pass for next week", "booking"),
    ("Could you book a charging slot at 9?", "booking"),
    ("How do I book a day pass?", "static"),
    ("Do I have to reserve parking?", "static"),
    ("What does 3 hours cost?", "dynamic"),
    ("Any spaces available at the moment?", "dynamic"),
    ("How many accessible spaces are on each floor?", "dynamic"),
    ("Is smoking allowed inside?", "static"),
    ("Why is the entrance closed for me?", "static"),
])
def test_classify(text, intent):
    assert classify(text) == intent


def test_booking_type_and_desire():
    assert booking_type("a day pass for Saturday") == "day_pass"
    assert booking_type("charge my EV") == "charging"
    assert booking_type("park my car") is None
    assert wants_booking("please book it") and not wants_booking("what is a booking reference?")
