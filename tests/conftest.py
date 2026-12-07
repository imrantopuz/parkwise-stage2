from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import pytest

from parkwise.clock import Clock
from parkwise.config import Settings
from parkwise.db import seed
from parkwise.db.repository import ParkingRepository
from parkwise.guardrails.pii import get_pii_detector
from parkwise.guardrails.policy import Guardrails
from parkwise.knowledge.store import KnowledgeBase
from parkwise.llm.embeddings import HashingEmbeddings
from tests.fakes import RecordingChatModel

ROOT = Path(__file__).resolve().parents[1]
_EXTRA_ENV = {"GOOGLE_API_KEY", "GEMINI_API_KEY"}
NOW = datetime(2026, 11, 16, 12, 0)  # Monday


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Tests must not depend on the developer's shell (e.g. a real GOOGLE_API_KEY or LLM_PROVIDER)."""
    for name in {f.upper() for f in Settings.model_fields} | _EXTRA_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def seeded_db(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("db") / "parking.db"
    seed.build(path, NOW, seed=42, verbose=False)
    return path


@pytest.fixture
def db_path(seeded_db, tmp_path) -> Path:
    """A fresh copy per test, so tests that create bookings don't affect each other."""
    path = tmp_path / "parking.db"
    shutil.copy(seeded_db, path)
    return path


@pytest.fixture
def clock() -> Clock:
    return Clock(NOW)


@pytest.fixture
def repo(db_path, clock) -> ParkingRepository:
    return ParkingRepository(db_path, clock)


@pytest.fixture(scope="session")
def pii():
    return get_pii_detector()


@pytest.fixture(scope="session")
def guardrails(pii) -> Guardrails:
    return Guardrails(pii)


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(_env_file=None, vector_backend="memory", embeddings_provider="hashing",
                    docs_dir=ROOT / "data" / "static")


@pytest.fixture(scope="session")
def kb(settings, pii) -> KnowledgeBase:
    kb = KnowledgeBase(settings, HashingEmbeddings(), pii)
    kb.ingest()
    return kb


@pytest.fixture
def fake_llm() -> RecordingChatModel:
    return RecordingChatModel(reply="Here is the answer.")


@pytest.fixture(scope="session")
def qa() -> list[dict]:
    return json.loads((ROOT / "eval" / "qa_dataset.json").read_text(encoding="utf-8"))["items"]


@pytest.fixture
def hitl(repo, guardrails):
    """Admin agent with a recording mailer and a fake LLM; returns a namespace of the parts."""
    from types import SimpleNamespace

    from parkwise.hitl.admin_agent import AdminAgent
    from parkwise.hitl.store import ApprovalStore
    from tests.fakes import RecordingMailer

    store, mailer = ApprovalStore(repo), RecordingMailer()
    llm = RecordingChatModel(reply="Approval recommended: plenty of passes left and no warnings.")
    agent = AdminAgent(llm=llm, repo=repo, store=store, mailer=mailer, guardrails=guardrails,
                       public_base_url="http://localhost:8000", admin_email="admin@parkwise.local", timeout_min=60)
    return SimpleNamespace(agent=agent, store=store, mailer=mailer, llm=llm, repo=repo)


def book_day_pass(repo, plate: str = "34 KLM 482", day: str = "2026-11-19", session: str = "chat-1"):
    """Create a pending day pass and the matching approval request message."""
    from datetime import date

    from parkwise.hitl.messages import ApprovalRequest, reference_for

    res = repo.create_day_pass("Ayşe", "Demir", plate, date.fromisoformat(day))
    return res, ApprovalRequest(kind="day_pass", reservation_id=res["id"],
                                reference=reference_for("day_pass", res["id"]), session_id=session)
