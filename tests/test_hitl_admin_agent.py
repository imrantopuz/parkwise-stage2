import sqlite3
from datetime import timedelta

from parkwise.hitl.admin_agent import AdminAgent
from parkwise.hitl.messages import AdminDecision
from tests.conftest import book_day_pass


def _escalate(h, **kw):
    _, req = book_day_pass(h.repo, **kw)
    h.agent.escalate(req)
    return req


def test_escalation_emails_the_administrator_with_details_checks_and_a_signed_link(hitl):
    req = _escalate(hitl)
    email = hitl.mailer.sent[0]
    assert email.to == "admin@parkwise.local" and req.reference in email.subject
    for expected in ("Ayşe Demir", "34 KLM 482", "45 USD", "Day passes left", "Approval recommended"):
        assert expected in email.text
    token = email.text.split("token=")[1].split()[0]
    assert hitl.agent.verify_token(req.reference, token)
    assert not hitl.agent.verify_token(req.reference, "guessed")
    stored = hitl.store.get(req.reference)
    assert stored["email_status"] == "sent" and stored["assessment"].startswith("Approval recommended")


def test_llm_never_sees_names_or_plates_and_has_a_rule_fallback(hitl, repo, guardrails):
    _escalate(hitl)
    prompt = hitl.llm.last_prompt
    assert "Ayşe" not in prompt and "34 KLM 482" not in prompt and "day pass" in prompt.lower()
    hitl.llm.fail = True  # LLM down: the deterministic note is used, the e-mail still goes out
    with sqlite3.connect(repo.db_path) as c:
        plate = c.execute("SELECT car_plate FROM subscribers WHERE valid_until >= '2026-11-16' LIMIT 1").fetchone()[0]
    req = _escalate(hitl, plate=plate, day="2026-11-20", session="chat-2")
    note = hitl.store.get(req.reference)["assessment"]
    assert note.startswith("Check before approving") and "subscriber" in note
    assert hitl.mailer.sent[-1].text.count("WARNING") >= 1


def test_approval_sends_the_payment_link_to_the_chat_session(hitl):
    req = _escalate(hitl)
    result = hitl.agent.decide(AdminDecision(reference=req.reference, action="approve", decided_by="email_link"))
    assert result.ok and result.request["reservation"]["status"] == "awaiting_payment"
    [note] = hitl.store.pop_notifications("chat-1")
    assert "approved" in note["message"] and f"/pay/day_pass/{result.request['reservation_id']}" in note["message"]
    again = hitl.agent.decide(AdminDecision(reference=req.reference, action="refuse", reason="x"))
    assert not again.ok and "already approved" in again.message


def test_refusal_reason_reaches_the_user_with_other_peoples_data_masked(hitl):
    req = _escalate(hitl)
    result = hitl.agent.decide(AdminDecision(reference=req.reference, action="refuse",
                                             reason="Ayşe, call John Smith on 0532 111 22 33 first"))
    msg = hitl.store.pop_notifications("chat-1")[0]["message"]
    assert result.ok and "could not approve" in msg and "Ayşe" in msg  # the customer's own name may stay
    assert "0532 111 22 33" not in msg and "John Smith" not in msg


def test_admin_chat_rules_act_at_once_but_llm_readings_need_confirmation(hitl):
    first = _escalate(hitl)
    assert "1 request(s) waiting" in hitl.agent.chat("a1", "list")
    assert "approved" in hitl.agent.chat("a1", f"approve {first.reference}")

    second = _escalate(hitl, plate="06 AB 1234", day="2026-11-20", session="chat-2")
    hitl.llm.reply = f'{{"action": "refuse", "reference": "{second.reference}", "reason": "maintenance work"}}'
    answer = hitl.agent.chat("a1", "the one on Friday can't happen, we have maintenance")
    assert "Shall I do it?" in answer and hitl.store.get(second.reference)["status"] == "pending"
    assert "refused" in hitl.agent.chat("a1", "yes")
    assert hitl.store.get(second.reference)["reason"] == "maintenance work"


def test_admin_can_cancel_an_llm_reading_and_unclear_messages_change_nothing(hitl):
    req = _escalate(hitl)
    hitl.llm.reply = f'{{"action": "approve", "reference": "{req.reference}"}}'
    assert "Shall I do it?" in hitl.agent.chat("a2", "sure, that one is fine")
    assert hitl.agent.chat("a2", "no") == "OK, nothing changed."
    hitl.llm.reply = "no idea"
    assert "not sure" in hitl.agent.chat("a2", "what about the weather")
    assert hitl.store.get(req.reference)["status"] == "pending"


def test_unanswered_requests_expire_and_the_user_is_told(hitl):
    req = _escalate(hitl)
    real_now = hitl.store.now
    hitl.store.now = lambda: real_now() + timedelta(minutes=61)
    assert hitl.agent.expire_stale() == [req.reference]
    got = hitl.store.get(req.reference)
    assert got["status"] == "expired" and got["reservation"]["status"] == "cancelled"
    assert "expired" in hitl.store.pop_notifications("chat-1")[0]["message"]


def test_agent_without_llm_works_with_rules_only(repo, guardrails, hitl):
    agent = AdminAgent(llm=None, repo=repo, store=hitl.store, mailer=hitl.mailer, guardrails=guardrails,
                       public_base_url="http://x", admin_email="a@b")
    _, req = book_day_pass(repo)
    agent.escalate(req)
    assert hitl.store.get(req.reference)["assessment"] == "No warnings found: approval recommended."
    assert "not sure" in agent.chat("a3", "that one is fine")
    assert "approved" in agent.chat("a3", f"approve {req.reference}")
