from parkwise.graph.booking import BookingFlow


def run(flow, turns, booking=None):
    reply = None
    for t in turns:
        reply = flow.step(booking, t)
        booking = reply.booking
    return reply


def test_day_pass_happy_path_creates_reservation(repo):
    flow = BookingFlow(repo, "http://localhost:8000")
    reply = run(flow, ["I'd like to book a day pass in 3 days", "Ayşe Demir", "34 KLM 482", "yes"])
    assert reply.booking is None and reply.created["kind"] == "day_pass"
    assert reply.created["reference"].startswith("DP-") and reply.created["status"] == "pending_approval"
    assert "administrator" in reply.message and "/pay/" not in reply.message  # payment link only after approval
    row = repo.get_reservation("day_pass", reply.created["id"])
    assert (row["name"], row["surname"], row["car_plate"], row["pass_date"]) == ("Ayşe", "Demir", "34 KLM 482", "2026-11-19")


def test_charging_flow_collects_all_fields_in_one_message(repo):
    flow = BookingFlow(repo, "http://x")
    reply = flow.step(None, "Book a charger tomorrow at 03:00 for 30 minutes, my name is Ali Veli, plate 06 AB 1234, "
                            "valet please")
    assert reply.booking["awaiting"] == "confirm" and "20 USD" in reply.message
    done = flow.step(reply.booking, "yes")
    assert done.created["kind"] == "charging"
    assert repo.get_reservation("charging", done.created["id"])["after_charge_action"] == "valet"


def test_validation_rejects_bad_input(repo):
    flow = BookingFlow(repo, "http://x")
    assert "at most 60 minutes" in flow.step(None, "Book a charger tomorrow at 10:00 for 90 minutes").message
    assert "in the past" in flow.step(None, "Book a day pass for yesterday").message
    assert "sold out" in flow.step(None, "Book a day pass for next Saturday").message
    r = run(flow, ["Book a charger tomorrow", "Can Öztürk", "ABC 12"])
    assert r.booking["awaiting"] == "car_plate" and "valid Turkish number plate" in r.message
    assert "hour or half hour" in flow.step(None, "Book a charger tomorrow at 10:15").message


def test_abort_and_decline_reserve_nothing(repo):
    flow = BookingFlow(repo, "http://x")
    r = flow.step(None, "Book a day pass in 3 days")
    assert flow.step(r.booking, "cancel").booking is None
    r = run(flow, ["Book a day pass in 3 days", "Ali Veli", "34 KLM 482"])
    left = repo.day_passes_left(__import__("datetime").date(2026, 11, 19))
    assert flow.step(r.booking, "no").created is None
    assert repo.day_passes_left(__import__("datetime").date(2026, 11, 19)) == left


def test_self_move_warning_and_type_question(repo):
    flow = BookingFlow(repo, "http://x")
    assert "day pass" in flow.step(None, "I want to make a booking").message.lower()
    r = run(flow, ["Book a charger tomorrow at 04:30 for 60 minutes", "Elif Şahin", "35 TR 905", "I'll move it myself"])
    assert r.booking["awaiting"] == "confirm" and "not guaranteed" in r.message
