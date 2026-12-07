"""FastAPI service exposing the chatbot.

    uvicorn parkwise.api.main:app --reload
"""
from __future__ import annotations

import html
import logging
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import parse_qs

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from parkwise import __version__
from parkwise.clock import Clock
from parkwise.config import Provider, Settings, get_settings
from parkwise.db import migrations, seed
from parkwise.db.repository import ParkingRepository
from parkwise.graph.agent import ParkingAgent, SessionStore, chat
from parkwise.guardrails.pii import get_pii_detector
from parkwise.guardrails.policy import Guardrails
from parkwise.hitl import messages as hitl_messages
from parkwise.hitl.admin_agent import AdminAgent
from parkwise.hitl.mailer import get_mailer
from parkwise.hitl.messages import AdminDecision, ApprovalRequest
from parkwise.hitl.store import ApprovalStore
from parkwise.knowledge.store import KnowledgeBase
from parkwise.llm.embeddings import get_embeddings
from parkwise.llm.factory import LLMConfigError, get_chat_model, model_name

log = logging.getLogger("parkwise.api")


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)
    provider: Provider | None = None


class ChatResponse(BaseModel):
    answer: str
    intent: str
    provider: str
    model: str
    sources: list[str] = []
    blocked: bool = False
    block_reason: str | None = None
    booking_in_progress: bool = False
    booking_created: dict | None = None
    timings_ms: dict[str, float] = {}
    llm_error: str | None = None
    price_check: str | None = None
    approval: dict | None = None  # Stage 2: the request sent to the administrator this turn
    notifications: list[str] = []  # Stage 2: administrator decisions that arrived since the last turn


class AdminDecisionIn(BaseModel):
    action: Literal["approve", "refuse"]
    reason: str | None = Field(default=None, max_length=500)


class AdminChatIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


class AppState:
    """Shared resources: one repository, one knowledge base, one compiled graph per LLM provider.

    All pipelines share one session store, so a session keeps its booking state even if the user
    switches provider mid-conversation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.clock = Clock(settings.clock_override)
        self.repo = ParkingRepository(settings.db_path, self.clock)
        self.pii = get_pii_detector()
        self.guardrails = Guardrails(self.pii)
        self.kb = KnowledgeBase(settings, get_embeddings(settings), self.pii)
        self.sessions = SessionStore()
        self.kb_error: str | None = None
        self._graphs: dict[str, object] = {}
        self._lock = threading.Lock()
        # Stage 2: the admin agent, its store and the e-mail sender
        self.approvals = ApprovalStore(self.repo)
        self.admin_agent = AdminAgent(llm=self._admin_llm(), repo=self.repo, store=self.approvals,
                                      mailer=get_mailer(settings), guardrails=self.guardrails,
                                      public_base_url=settings.public_base_url, admin_email=settings.admin_email,
                                      timeout_min=settings.approval_timeout_min)
        self.background_delivery = True

    def _admin_llm(self):
        try:
            return get_chat_model(self.settings.admin_llm_provider or self.settings.llm_provider, self.settings)
        except LLMConfigError as exc:
            log.warning("Admin agent runs without an LLM (rules only): %s", exc)
            return None

    def escalate(self, created: dict, session_id: str) -> dict:
        """Chatbot → admin agent."""
        req = ApprovalRequest(kind=created["kind"], reservation_id=created["id"], reference=created["reference"],
                              session_id=session_id)
        return self.admin_agent.escalate(req, background=self.background_delivery)

    def deliver_notifications(self, session_id: str) -> list[str]:
        """Admin agent → chatbot: decisions for this session, also added to its history."""
        self.admin_agent.expire_stale()
        notes = [n["message"] for n in self.approvals.pop_notifications(session_id)]
        for note in notes:
            self.sessions.add_assistant_message(session_id, note)
        return notes

    def graph(self, provider: Provider):
        with self._lock:
            if provider not in self._graphs:
                llm = get_chat_model(provider, self.settings)
                agent = ParkingAgent(llm=llm, retriever=self.kb.search, repo=self.repo, guardrails=self.guardrails,
                                     public_base_url=self.settings.public_base_url, k=self.settings.retrieval_k,
                                     escalate=self.escalate)
                self._graphs[provider] = agent.build(self.sessions)
            return self._graphs[provider]


def _ensure_knowledge(state: AppState) -> bool:
    """Index the documents if the vector store is empty. Returns True when the knowledge base is ready."""
    try:
        if state.kb.count() == 0:
            stats = state.kb.ingest()
            log.info("Auto-ingested %s chunks (masked PII: %s)", stats.chunks, stats.masked_entities)
        state.kb_error = None
        return True
    except Exception as exc:
        state.kb_error = f"{type(exc).__name__}: {exc}"
        log.error("Knowledge base not ready: %s", state.kb_error)
        return False


def _ingest_retry_loop(state: AppState, attempts: int = 40, delay_s: float = 15) -> None:
    for _ in range(attempts):
        time.sleep(delay_s)
        if _ensure_knowledge(state):
            return


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore"):  # one line per Weaviate/Ollama HTTP call is too much
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not settings.db_path.exists() and settings.seed_if_missing:
        log.info("Database %s not found: generating synthetic data", settings.db_path)
        seed.build(settings.db_path, Clock(settings.clock_override).now(), verbose=False)
    if settings.db_path.exists():
        for change in migrations.migrate(settings.db_path):
            log.info("Database upgraded: %s", change)
    state = AppState(settings)
    if settings.auto_ingest and not _ensure_knowledge(state):
        # Weaviate or Ollama not reachable yet: keep retrying in the background instead of giving up.
        threading.Thread(target=_ingest_retry_loop, args=(state,), daemon=True).start()
    app.state.core = state
    yield
    state.kb.close()


app = FastAPI(title="ParkWise Central chatbot", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def timing_log(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s in %.0f ms", request.method, request.url.path, response.status_code,
             (time.perf_counter() - t0) * 1000)
    return response


def _core(request: Request) -> AppState:
    return request.app.state.core


@app.get("/health")
def health(request: Request) -> dict:
    core = _core(request)
    status: dict = {"status": "ok", "version": __version__, "llm_provider": core.settings.llm_provider}
    try:
        status["database"] = "ok" if core.repo.ping() else "empty"
    except Exception as exc:
        status["database"], status["status"] = f"error: {exc}", "degraded"
    try:
        status["knowledge_chunks"] = core.kb.count()
        status["vector_store"] = core.settings.vector_backend
    except Exception as exc:
        status["vector_store"], status["status"] = f"error: {exc}", "degraded"
    if core.kb_error and not status.get("knowledge_chunks"):
        status["status"], status["knowledge_error"] = "degraded", core.kb_error
    return status


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest, request: Request) -> ChatResponse:
    core = _core(request)
    provider = req.provider or core.settings.llm_provider
    try:
        graph = core.graph(provider)
    except LLMConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    notifications = core.deliver_notifications(req.session_id)
    t0 = time.perf_counter()
    state = chat(graph, req.session_id, req.message)
    timings = dict(state.get("timings") or {})
    timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
    log.info("session=%s intent=%s blocked=%s message=%r", req.session_id[:8], state.get("intent"),
             state.get("blocked"), state.get("safe_input"))  # masked text only
    return ChatResponse(
        answer=state.get("answer", ""), intent=state.get("intent", ""), provider=provider,
        model=model_name(provider, core.settings), sources=state.get("sources") or [],
        blocked=bool(state.get("blocked")), block_reason=state.get("block_reason"),
        booking_in_progress=bool(state.get("booking")), booking_created=state.get("booking_created"),
        timings_ms=timings, llm_error=state.get("llm_error"), price_check=state.get("price_check"),
        approval=state.get("approval"), notifications=notifications,
    )


@app.get("/chat/{session_id}/notifications")
def chat_notifications(session_id: str, request: Request) -> dict:
    """Polled by the UI: administrator decisions for this chat session (each delivered once)."""
    return {"notifications": _core(request).deliver_notifications(session_id)}


def require_admin(request: Request, x_admin_token: str = Header(default="")) -> AppState:
    core = _core(request)
    if not secrets.compare_digest(x_admin_token, core.settings.admin_token.get_secret_value()):
        raise HTTPException(status_code=401, detail="Invalid admin token")
    return core


@app.post("/admin/ingest")
def admin_ingest(core: AppState = Depends(require_admin)) -> dict:
    stats = core.kb.ingest()
    return {"chunks": stats.chunks, "masked_entities": stats.masked_entities, "collection": stats.collection}


# ------------------------------------------------------------- mock payment
_PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ParkWise payment</title><style>body{{font-family:system-ui;max-width:480px;margin:40px auto;padding:0 16px}}
.card{{border:1px solid #ccc;border-radius:12px;padding:20px}}button{{font-size:16px;padding:10px 18px}}
.note{{color:#666;font-size:13px}}</style></head><body><div class="card">{body}</div>
<p class="note">Simulated payment page for the demo: no card data is collected.</p></body></html>"""


def _reservation_or_404(core: AppState, kind: Literal["day_pass", "charging"], rid: int) -> dict:
    res = core.repo.get_reservation(kind, rid)
    if not res:
        raise HTTPException(status_code=404, detail="Reservation not found")
    return res


@app.get("/pay/{kind}/{rid}", response_class=HTMLResponse)
def payment_page(kind: Literal["day_pass", "charging"], rid: int, request: Request) -> str:
    res = _reservation_or_404(_core(request), kind, rid)
    what = (f"Day pass for {res['pass_date']}" if kind == "day_pass"
            else f"EV charging {res['start_ts'][:16]} - {res['end_ts'][11:16]} ({res['charger_id']})")
    ref = ("DP-" if kind == "day_pass" else "CH-") + f"{rid:06d}"
    if res["status"] == "pending_approval":
        body = (f"<h2>{ref}</h2><p>{html.escape(what)}</p><p>Waiting for the administrator's approval. "
                "You can pay as soon as it is approved.</p>")
    elif res["status"] != "awaiting_payment":
        body = f"<h2>{ref}</h2><p>{html.escape(what)}</p><p>Status: <b>{html.escape(res['status'])}</b></p>"
    else:
        body = (f"<h2>Pay {ref}</h2><p>{html.escape(what)}</p><p>Amount: <b>{res['price_usd']:g} USD</b></p>"
                f'<form method="post"><button type="submit">Pay (simulated)</button></form>')
    return _PAGE.format(body=body)


@app.post("/pay/{kind}/{rid}", response_class=HTMLResponse)
def pay(kind: Literal["day_pass", "charging"], rid: int, request: Request) -> str:
    core = _core(request)
    _reservation_or_404(core, kind, rid)
    ok = core.repo.mark_paid(kind, rid)
    msg = "Payment received. Your booking is now <b>paid</b>." if ok else "This booking is not awaiting payment."
    return _PAGE.format(body=f"<h2>Thank you</h2><p>{msg}</p>")


# ------------------------------------------------- Stage 2: administrator approval
def _public_request(r: dict) -> dict:
    out = {k: v for k, v in r.items() if k != "token_hash"}
    out["description"] = hitl_messages.describe(r["kind"], r["reservation"])
    return out


@app.get("/admin/approvals")
def list_approvals(status: Literal["pending", "approved", "refused", "expired"] | None = None, limit: int = 50,
                   core: AppState = Depends(require_admin)) -> dict:
    core.admin_agent.expire_stale()
    return {"requests": [_public_request(r) for r in core.approvals.list(status, limit)]}


@app.post("/admin/approvals/{reference}/decision")
def decide_approval(reference: str, body: AdminDecisionIn, core: AppState = Depends(require_admin)) -> dict:
    result = core.admin_agent.decide(AdminDecision(reference=reference, action=body.action, reason=body.reason,
                                                   decided_by="api"))
    if result.request is None:
        raise HTTPException(status_code=404, detail=result.message)
    if not result.ok:
        raise HTTPException(status_code=409, detail=result.message)
    return {"message": result.message, "request": _public_request(result.request)}


@app.post("/admin/agent")
def admin_agent_chat(body: AdminChatIn, core: AppState = Depends(require_admin)) -> dict:
    """Chat with the admin agent: 'list', 'approve DP-000123', or free text it interprets (and confirms)."""
    return {"answer": core.admin_agent.chat(body.session_id, body.message)}


# Pages opened from the e-mail. The secret token in the link replaces the admin token; GET only shows
# the request (link scanners in mail clients must not decide anything), POST decides.
_ADMIN_PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ParkWise approval</title><style>body{{font-family:system-ui;max-width:560px;margin:40px auto;padding:0 16px}}
.card{{border:1px solid #ccc;border-radius:12px;padding:20px}}td{{padding:3px 12px 3px 0}}
textarea{{width:100%;box-sizing:border-box;font:inherit}}button{{font-size:16px;padding:10px 18px;margin:8px 8px 0 0;
border:0;border-radius:8px;color:#fff}}.ok{{background:#2f9e5b}}.no{{background:#d64933}}.note{{color:#666;font-size:13px}}
</style></head><body><div class="card">{body}</div></body></html>"""


def _review_body(r: dict, token: str, preselect: str | None) -> str:
    e, res = html.escape, r["reservation"]
    rows = [("Reference", r["reference"]), ("Request", hitl_messages.describe(r["kind"], res)),
            ("Customer", f"{res.get('name')} {res.get('surname')}"), ("Number plate", res.get("car_plate")),
            ("Price", f"{res.get('price_usd', 0):g} USD"), ("Status", r["status"])]
    table = "".join(f"<tr><td>{e(k)}</td><td><b>{e(str(v))}</b></td></tr>" for k, v in rows)
    note = f"<p><b>Assistant's note:</b> {e(r['assessment'] or '-')}</p>"
    if r["status"] != "pending":
        why = f"<p>Reason: {e(r['reason'])}</p>" if r["reason"] else ""
        return f"<h2>{e(r['reference'])}</h2><table>{table}</table>{why}<p>Already {e(r['status'])}.</p>"
    hint = "Reason for the customer (required to refuse)" if preselect == "refuse" else "Reason (shown to the customer if you refuse)"
    return (f"<h2>Approve {e(r['reference'])}?</h2><table>{table}</table>{note}<form method='post'>"
            f"<input type='hidden' name='token' value='{e(token)}'><label>{hint}<br>"
            f"<textarea name='reason' rows='3'></textarea></label><br>"
            f"<button class='ok' name='action' value='approve'>Approve</button>"
            f"<button class='no' name='action' value='refuse'>Refuse</button></form>"
            f"<p class='note'>The customer is told in the chat right away.</p>")


def _request_with_token(core: AppState, reference: str, token: str) -> dict:
    r = core.approvals.get(reference)
    if r is None or not core.admin_agent.verify_token(reference, token):
        raise HTTPException(status_code=404, detail="Request not found or link invalid")
    return r


@app.get("/admin/approvals/{reference}/review", response_class=HTMLResponse)
def review_page(reference: str, request: Request, token: str = Query(default=""),
                action: Literal["approve", "refuse"] | None = None) -> str:
    core = _core(request)
    core.admin_agent.expire_stale()
    return _ADMIN_PAGE.format(body=_review_body(_request_with_token(core, reference, token), token, action))


@app.post("/admin/approvals/{reference}/review", response_class=HTMLResponse)
async def review_submit(reference: str, request: Request) -> str:
    form = {k: v[0] for k, v in parse_qs((await request.body()).decode()).items()}
    core = _core(request)
    _request_with_token(core, reference, form.get("token", ""))
    action, reason = form.get("action"), (form.get("reason") or "").strip() or None
    if action not in ("approve", "refuse"):
        raise HTTPException(status_code=422, detail="action must be approve or refuse")
    if action == "refuse" and not reason:
        r = core.approvals.get(reference)
        return _ADMIN_PAGE.format(body="<p style='color:#d64933'>Please give a reason for the customer.</p>"
                                  + _review_body(r, form["token"], "refuse"))
    result = core.admin_agent.decide(AdminDecision(reference=reference, action=action, reason=reason,
                                                   decided_by="email_link"))
    return _ADMIN_PAGE.format(body=f"<h2>{'Done' if result.ok else 'Nothing changed'}</h2>"
                                   f"<p>{html.escape(result.message)}</p>")
