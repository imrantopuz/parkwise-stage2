"""Streamlit page tests with Streamlit's AppTest (no browser, no running API)."""
import sys

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.conftest import ROOT

UI_DIR = ROOT / "ui"


@pytest.fixture
def fake_api(monkeypatch):
    """Patch the HTTP client the page imports (`from client import ChatClient`)."""
    monkeypatch.syspath_prepend(str(UI_DIR))
    import client  # the same module object the page will import

    calls = []
    monkeypatch.setattr(client.ChatClient, "health", lambda self: {
        "status": "ok", "knowledge_chunks": 72})

    def chat(self, session_id, message, provider=None):
        calls.append((message, provider))
        return {"answer": f"Echo: {message}", "intent": "static", "provider": provider, "model": "fake",
                "sources": ["floors_layout#height_limits"], "timings_ms": {"total": 5.0}}

    monkeypatch.setattr(client.ChatClient, "chat", chat)
    monkeypatch.setattr(client.ChatClient, "notifications", lambda self, sid: [])
    st.cache_resource.clear()  # the page caches its ChatClient; start each test with a fresh one
    yield calls
    st.cache_resource.clear()
    sys.modules.pop("client", None)


def test_page_renders_with_health_status(fake_api):
    at = AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value.endswith("ParkWise Assistant")
    assert any("72 knowledge chunks" in s.value for s in at.success)
    assert len(at.button) >= 6  # example questions + new conversation


def test_chat_message_goes_to_api_and_answer_is_shown(fake_api):
    at = AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=30).run()
    at.chat_input[0].set_value("Where can I park a camper van?").run()
    assert not at.exception
    assert fake_api == [("Where can I park a camper van?", "ollama")]
    assert any("Echo: Where can I park a camper van?" in m.value for m in at.markdown)


def test_booking_waiting_for_admin_and_decision_shown_with_bell(fake_api, monkeypatch):
    import client

    def chat(self, session_id, message, provider=None):
        return {"answer": "Sent to the administrator. Reference: DP-000123.", "intent": "booking",
                "provider": provider, "model": "fake", "timings_ms": {"total": 1.0},
                "approval": {"reference": "DP-000123", "status": "pending"}, "notifications": []}

    monkeypatch.setattr(client.ChatClient, "chat", chat)
    at = AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=30).run()
    at.chat_input[0].set_value("yes").run()
    assert not at.exception and at.session_state.waiting_refs == ["DP-000123"]
    assert any("Waiting for the administrator" in c.value for c in at.caption)

    monkeypatch.setattr(client.ChatClient, "notifications",
                        lambda self, sid: ["Good news: the administrator approved DP-000123."])
    at.run()
    assert any("🔔 Good news" in m.value for m in at.markdown) and at.session_state.waiting_refs == []


ADMIN_PAGE = UI_DIR / "pages" / "1_Administrator.py"
REQUEST = {"reference": "DP-000123", "status": "pending", "description": "day pass for Thursday 19 November 2026",
           "created_at": "2026-12-03 10:00:00", "email_status": "sent", "assessment": "Approval recommended.",
           "decided_by": None, "reason": None, "decided_at": None,
           "reservation": {"name": "Ali", "surname": "Veli", "car_plate": "34 KLM 482", "price_usd": 45.0}}


@pytest.fixture
def fake_admin(fake_api, monkeypatch):
    import client

    calls = []
    monkeypatch.setattr(client.ChatClient, "approvals", lambda self, token, status=None: [dict(REQUEST)])
    monkeypatch.setattr(client.ChatClient, "decide", lambda self, token, ref, action, reason=None: calls.append(
        (token, ref, action, reason)) or {"message": f"{ref} {action}d."})
    monkeypatch.setattr(client.ChatClient, "admin_chat", lambda self, token, sid, msg: f"echo {msg}")
    return calls


def test_admin_page_asks_for_the_token_first(fake_admin):
    at = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
    assert not at.exception and any("admin token" in i.value for i in at.info)


def test_admin_page_lists_requests_and_refusing_needs_a_reason(fake_admin):
    at = AppTest.from_file(str(ADMIN_PAGE), default_timeout=30).run()
    at.text_input(key="admin_token").set_value("secret").run()
    assert any("DP-000123" in m.value for m in at.markdown)
    at.button(key="refuse-DP-000123").click().run()
    assert fake_admin == [] and any("reason" in w.value for w in at.warning)
    at.text_input(key="reason-DP-000123").set_value("event").run()
    at.button(key="refuse-DP-000123").click().run()
    assert fake_admin == [("secret", "DP-000123", "refuse", "event")]
    assert any("DP-000123 refused." in s.value for s in at.success)
