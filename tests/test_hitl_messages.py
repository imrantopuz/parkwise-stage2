from parkwise.hitl import messages as M

DAY = {"reservation_id": 7, "pass_date": "2026-11-19", "price_usd": 45.0}
CHARGE = {"reservation_id": 9, "start_ts": "2026-11-17 14:00:00", "end_ts": "2026-11-17 14:30:00",
          "price_usd": 20.0, "charger_id": "C05"}


def test_references_and_descriptions():
    assert M.reference_for("day_pass", 7) == "DP-000007" and M.reference_for("charging", 9) == "CH-000009"
    assert M.describe("day_pass", DAY) == "day pass for Thursday 19 November 2026"
    assert M.describe("charging", CHARGE) == "EV charging slot on Tuesday 17 November, 14:00-14:30"


def test_user_texts_are_built_by_code_with_exact_link_and_terms():
    pending = M.pending_message("day_pass", "DP-000007", DAY)
    assert "administrator" in pending and "/pay/" not in pending and "Nothing has been charged" in pending
    approved = M.approved_message("day_pass", "DP-000007", DAY, "http://localhost:8000/")
    assert "http://localhost:8000/pay/day_pass/7" in approved and "45 USD" in approved
    assert "17 November 2026" in approved  # free cancellation two days before
    assert "charger C05" in M.approved_message("charging", "CH-000009", CHARGE, "http://x")
    assert "Reason: full for an event." in M.refused_message("day_pass", "DP-000007", DAY, "full for an event")
    assert "Reason" not in M.refused_message("day_pass", "DP-000007", DAY, "  ")
    assert "expired" in M.expired_message("charging", "CH-000009", CHARGE)
