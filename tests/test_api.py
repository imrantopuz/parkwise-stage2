import pytest
from fastapi.testclient import TestClient

from parkwise.config import get_settings
from tests.conftest import ROOT
from tests.fakes import RecordingChatModel


@pytest.fixture
def client(db_path, monkeypatch):
    for key, value in {"VECTOR_BACKEND": "memory", "EMBEDDINGS_PROVIDER": "hashing", "DB_PATH": str(db_path),
                       "DOCS_DIR": str(ROOT / "data" / "static"), "CLOCK_OVERRIDE": "2026-11-16T12:00",
                       "ADMIN_TOKEN": "secret", "LLM_PROVIDER": "ollama"}.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    monkeypatch.setattr("parkwise.api.main.get_chat_model", lambda provider, s: RecordingChatModel(reply="Fake answer"))
    from parkwise.api.main import app

    with TestClient(app) as c:
        c.app.state.core.background_delivery = False  # e-mail step runs inline, so tests are deterministic
        yield c
    get_settings.cache_clear()


def test_health_reports_database_and_knowledge(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["database"] == "ok" and h["knowledge_chunks"] == 72


def test_chat_returns_answer_sources_and_timings(client):
    r = client.post("/chat", json={"session_id": "abc", "message": "Where can I park a camper van?"})
    body = r.json()
    assert r.status_code == 200 and body["answer"] == "Fake answer" and body["intent"] == "static"
    assert body["sources"] and body["timings_ms"]["total"] > 0 and body["provider"] == "ollama"


def test_booking_and_simulated_payment(client):
    for msg in ["Book a day pass in 3 days", "Ali Veli", "34 KLM 482"]:
        client.post("/chat", json={"session_id": "pay", "message": msg})
    body = client.post("/chat", json={"session_id": "pay", "message": "yes"}).json()
    created = body["booking_created"]
    assert created["status"] == "pending_approval" and body["approval"]["reference"] == created["reference"]
    assert "Waiting for the administrator" in client.get(f"/pay/day_pass/{created['id']}").text
    r = client.post(f"/admin/approvals/{created['reference']}/decision", json={"action": "approve"},
                    headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200
    page = client.get(f"/pay/day_pass/{created['id']}")
    assert page.status_code == 200 and "45 USD" in page.text
    assert "paid" in client.post(f"/pay/day_pass/{created['id']}").text
    assert client.get("/pay/day_pass/999999").status_code == 404


def test_admin_ingest_requires_token_and_validation(client):
    assert client.post("/admin/ingest").status_code == 401
    r = client.post("/admin/ingest", headers={"X-Admin-Token": "secret"})
    assert r.status_code == 200 and r.json()["chunks"] == 72
    assert client.post("/chat", json={"session_id": "", "message": "hi"}).status_code == 422


def test_gemini_without_key_gives_clear_error(client, monkeypatch):
    from parkwise.llm.factory import get_chat_model

    monkeypatch.setattr("parkwise.api.main.get_chat_model", get_chat_model)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client.app.state.core.settings = client.app.state.core.settings.model_copy(update={"google_api_key": None})
    r = client.post("/chat", json={"session_id": "g", "message": "hello", "provider": "gemini"})
    assert r.status_code == 400 and "GOOGLE_API_KEY" in r.json()["detail"]


def test_openai_without_key_gives_clear_error(client, monkeypatch):
    from parkwise.llm.factory import get_chat_model

    monkeypatch.setattr("parkwise.api.main.get_chat_model", get_chat_model)
    client.app.state.core.settings = client.app.state.core.settings.model_copy(update={"openai_api_key": None})
    r = client.post("/chat", json={"session_id": "o", "message": "hello", "provider": "openai"})
    assert r.status_code == 400 and "OPENAI_API_KEY" in r.json()["detail"]
    r = client.post("/chat", json={"session_id": "o", "message": "hello", "provider": "mistral"})
    assert r.status_code == 422  # unknown providers are rejected by request validation


ADMIN = {"X-Admin-Token": "secret"}


def _book(client, session="hitl"):
    for msg in ["Book a day pass in 3 days", "Ali Veli", "34 KLM 482"]:
        client.post("/chat", json={"session_id": session, "message": msg})
    return client.post("/chat", json={"session_id": session, "message": "yes"}).json()["booking_created"]


def test_admin_api_lists_and_decides_and_the_user_is_notified(client):
    created = _book(client)
    assert client.get("/admin/approvals").status_code == 401
    pending = client.get("/admin/approvals", params={"status": "pending"}, headers=ADMIN).json()["requests"]
    assert [r["reference"] for r in pending] == [created["reference"]] and "token_hash" not in pending[0]
    assert pending[0]["email_status"] == "disabled"  # no SMTP_HOST in tests
    r = client.post(f"/admin/approvals/{created['reference']}/decision", headers=ADMIN,
                    json={"action": "refuse", "reason": "fully booked for an event"})
    assert r.status_code == 200 and r.json()["request"]["status"] == "refused"
    assert client.post(f"/admin/approvals/{created['reference']}/decision", headers=ADMIN,
                       json={"action": "approve"}).status_code == 409
    assert client.post("/admin/approvals/DP-999999/decision", headers=ADMIN,
                       json={"action": "approve"}).status_code == 404
    body = client.post("/chat", json={"session_id": "hitl", "message": "How much is a day pass?"}).json()
    assert len(body["notifications"]) == 1 and "fully booked for an event" in body["notifications"][0]
    assert client.get("/chat/hitl/notifications").json() == {"notifications": []}  # delivered once


def test_email_link_page_needs_the_token_and_decides_on_post_only(client):
    created = _book(client, "mail")
    core = client.app.state.core
    token = "known-token"
    import sqlite3

    from parkwise.hitl.admin_agent import token_hash
    with sqlite3.connect(core.settings.db_path) as c:
        c.execute("UPDATE approval_requests SET token_hash = ? WHERE reference = ?",
                  (token_hash(token), created["reference"]))
    url = f"/admin/approvals/{created['reference']}/review"
    assert client.get(url, params={"token": "wrong"}).status_code == 404
    page = client.get(url, params={"token": token})
    assert page.status_code == 200 and "Approve" in page.text and "Ali Veli" in page.text
    assert core.approvals.get(created["reference"])["status"] == "pending"  # GET changed nothing
    form = {"token": token, "action": "refuse", "reason": ""}
    assert "Please give a reason" in client.post(url, data=form).text
    done = client.post(url, data={"token": token, "action": "approve", "reason": ""})
    assert "approved" in done.text and core.approvals.get(created["reference"])["status"] == "approved"
    notes = client.get("/chat/mail/notifications").json()["notifications"]
    assert len(notes) == 1 and f"/pay/day_pass/{created['id']}" in notes[0]


def test_admin_agent_endpoint(client):
    created = _book(client, "agent")
    assert client.post("/admin/agent", json={"session_id": "a", "message": "list"}).status_code == 401
    r = client.post("/admin/agent", headers=ADMIN, json={"session_id": "a", "message": "list"})
    assert created["reference"] in r.json()["answer"]
    r = client.post("/admin/agent", headers=ADMIN, json={"session_id": "a", "message": f"approve {created['reference']}"})
    assert "approved" in r.json()["answer"]
