"""The second agent: talks to the administrator on behalf of the chatbot (LangChain, LCEL).

    escalation   collect_checks ─► assess (LLM, rule fallback) ─► render_email ─► send_email
    admin reply  rules ──clear──► act
                   └─unclear─► interpret (LLM) ─► validate ─► ask the administrator to confirm ─► act
    act          update request + reservation ─► notify the user's chat session

What the LLM may and may not do:
- it writes the short note in the request e-mail and reads free-text replies of the administrator;
- it only sees masked text and booking facts without names or plates;
- it never decides alone: an LLM-interpreted decision is applied only after the administrator confirms it,
  and every text the user receives (prices, links, dates) is written by code."""
from __future__ import annotations

import hashlib
import html
import logging
import secrets
import threading
from dataclasses import dataclass, field
from datetime import date, datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

from parkwise.db.repository import ParkingRepository
from parkwise.extract import parse_yes_no
from parkwise.guardrails.policy import Guardrails
from parkwise.hitl import messages as M
from parkwise.hitl.commands import INTERPRET_PROMPT, Command, parse_command, parse_llm_json
from parkwise.hitl.mailer import Email, Mailer
from parkwise.hitl.messages import AdminDecision, ApprovalRequest
from parkwise.hitl.store import ApprovalStore

log = logging.getLogger(__name__)

ASSESS_PROMPT = """You assist the administrator of ParkWise Central, a car park, who must approve or refuse a reservation.
Using ONLY the FACTS and WARNINGS below, write one or two short sentences: your recommendation (approve, or check first) and why.
Do not invent anything. Plain text, no greeting.

FACTS:
{facts}

WARNINGS:
{warnings}"""

HELP = ("You can write for example:\n"
        "- `list` to see the requests waiting for you\n"
        "- `show DP-000123` for the details of one request\n"
        "- `approve DP-000123`\n"
        "- `refuse CH-000045 because the chargers are closed for maintenance`")


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass
class DecisionResult:
    ok: bool
    message: str
    request: dict | None = None


@dataclass
class _AdminSession:
    proposal: Command | None = None
    history: list[tuple[str, str]] = field(default_factory=list)


class AdminAgent:
    def __init__(self, *, llm: BaseChatModel | None, repo: ParkingRepository, store: ApprovalStore, mailer: Mailer,
                 guardrails: Guardrails, public_base_url: str, admin_email: str, timeout_min: int = 240):
        self.llm, self.repo, self.store, self.mailer, self.guard = llm, repo, store, mailer, guardrails
        self.base_url, self.admin_email, self.timeout_min = public_base_url.rstrip("/"), admin_email, timeout_min
        self._sessions: dict[str, _AdminSession] = {}
        self._lock = threading.Lock()
        fallback = RunnableLambda(self._fallback_assessment, name="rule_assessment")
        if llm is not None:
            self.assess_chain: Runnable = (ChatPromptTemplate.from_messages([("human", ASSESS_PROMPT)]) | llm
                                           | StrOutputParser()).with_fallbacks([fallback])
            self.interpret_chain: Runnable | None = (ChatPromptTemplate.from_messages([("human", INTERPRET_PROMPT)])
                                                     | llm | StrOutputParser())
        else:
            self.assess_chain, self.interpret_chain = fallback, None
        self.escalation: Runnable = (RunnableLambda(self._collect_checks, name="collect_checks")
                                     | RunnableLambda(self._assess, name="assess")
                                     | RunnableLambda(self._render_email, name="render_email")
                                     | RunnableLambda(self._send_email, name="send_email"))

    # ================================================== chatbot -> admin agent
    def escalate(self, req: ApprovalRequest, background: bool = False) -> dict:
        """Register the request (fast) and e-mail the administrator (in a thread when background=True,
        so the user's chat answer does not wait for the LLM note and the SMTP server)."""
        token = secrets.token_urlsafe(24)
        self.store.create(req, token_hash(token))
        log.info("Approval request %s registered for the administrator", req.reference)
        if background:
            threading.Thread(target=self._deliver_safely, args=(req.reference, token), daemon=True).start()
            return {"reference": req.reference, "status": "pending", "email_status": "queued"}
        out = self.deliver(req.reference, token)
        return {"reference": req.reference, "status": "pending", "email_status": out["email_status"]}

    def deliver(self, reference: str, token: str) -> dict:
        return self.escalation.invoke({"reference": reference, "token": token},
                                      config={"run_name": "admin_escalation", "metadata": {"reference": reference}})

    def _deliver_safely(self, reference: str, token: str) -> None:
        try:
            self.deliver(reference, token)
        except Exception as exc:  # never lose the request: it is already stored and visible on the admin page
            log.error("Delivering %s to the administrator failed: %s: %s", reference, type(exc).__name__, exc)
            self.store.set_delivery(reference, "", f"failed: {type(exc).__name__}")

    def verify_token(self, reference: str, token: str) -> bool:
        req = self.store.get(reference)
        return bool(req and token) and secrets.compare_digest(req["token_hash"], token_hash(token))

    # ---------------------------------------------------------- escalation steps
    def _collect_checks(self, x: dict) -> dict:
        req = self.store.get(x["reference"])
        if req is None:
            raise KeyError(f"unknown approval request {x['reference']}")
        res, kind = req["reservation"], req["kind"]
        facts, warnings = [], []
        today = self.repo.clock.today()
        if kind == "day_pass":
            d = date.fromisoformat(res["pass_date"])
            quota = int(self.repo.rules().get("day_pass_daily_quota", 50))
            left = self.repo.day_passes_left(d)
            facts += [f"Request: day pass for {d:%A %d %B %Y}, {res['price_usd']:g} USD, booked {(d - today).days} "
                      f"day(s) ahead.", f"Day passes left for that date (this request already counted): {left} of {quota}."]
            if self.repo.is_active_subscriber(res["car_plate"]):
                warnings.append("The plate belongs to an active subscriber; subscribers do not need a day pass.")
            if left <= 5:
                warnings.append(f"Only {left} day passes are left for that date.")
        else:
            start, end = datetime.fromisoformat(res["start_ts"]), datetime.fromisoformat(res["end_ts"])
            total = self.repo.capacity().get("chargers", 0)
            free = self.repo.free_chargers(start, end)
            facts += [f"Request: EV charging {start:%A %d %B} {start:%H:%M}-{end:%H:%M} on charger {res['charger_id']}, "
                      f"{res['price_usd']:g} USD, after charging: {res['after_charge_action']}.",
                      f"Chargers still free in that slot (this request already counted): {free} of {total}."]
            if free <= 2:
                warnings.append(f"Only {free} chargers are left free in that slot.")
        history = self.repo.plate_history(res["car_plate"])
        history["pending_approval"] = history.get("pending_approval", 0) - 1  # this request
        done = history.get("used", 0) + history.get("completed", 0)
        facts.append(f"Earlier visits with this plate: {done} completed, {history.get('no_show', 0)} no-show, "
                     f"{history.get('refused', 0)} refused.")
        if history.get("no_show", 0):
            warnings.append(f"{history['no_show']} earlier no-show(s) for this plate.")
        if history.get("refused", 0):
            warnings.append(f"{history['refused']} earlier request(s) for this plate were refused.")
        if history.get("pending_approval", 0) > 0:
            warnings.append("Another request for this plate is also waiting for approval.")
        return {**x, "request": req, "facts": facts, "warnings": warnings}

    @staticmethod
    def _fallback_assessment(x: dict) -> str:
        warnings = x["warnings"] if isinstance(x["warnings"], list) else [w for w in x["warnings"].split("\n") if
                                                                          w and w != "(none)"]
        if not warnings:
            return "No warnings found: approval recommended."
        return "Check before approving: " + " ".join(w.lstrip("- ") for w in warnings)

    def _assess(self, x: dict) -> dict:
        inputs = {"facts": "\n".join(f"- {f}" for f in x["facts"]),
                  "warnings": "\n".join(f"- {w}" for w in x["warnings"]) or "(none)"}
        note = str(self.assess_chain.invoke(inputs)).strip() or self._fallback_assessment(inputs)
        res = x["request"]["reservation"]
        note = self.guard.check_output(note[:600], allow={res.get("name"), res.get("surname"),
                                                          res.get("car_plate")} - {None}).masked_text
        return {**x, "assessment": note}

    def _render_email(self, x: dict) -> dict:
        req, res = x["request"], x["request"]["reservation"]
        ref, kind = req["reference"], req["kind"]
        link = f"{self.base_url}/admin/approvals/{ref}/review?token={x['token']}"
        rows = [("Reference", ref), ("Type", "Day pass" if kind == "day_pass" else "EV charging slot"),
                ("Customer", f"{res['name']} {res['surname']}"), ("Number plate", res["car_plate"]),
                ("When", M.describe(kind, res).split(" for ", 1)[-1].split(" on ", 1)[-1]),
                ("Price", f"{res['price_usd']:g} USD"), ("Requested at", res["created_at"])]
        if kind == "charging":
            rows.insert(5, ("After charging", res["after_charge_action"]))
        subject = f"[ParkWise] Approval needed: {ref}, {M.describe(kind, res)}"
        text = "\n".join(["A customer asked the ParkWise assistant for a reservation. Please approve or refuse it.",
                          "", *[f"{k}: {v}" for k, v in rows], "", "Checks:", *[f"- {f}" for f in x["facts"]],
                          *[f"- WARNING: {w}" for w in x["warnings"]], "", f"Assistant's note: {x['assessment']}", "",
                          f"Approve or refuse: {link}",
                          f"Or on the admin page / admin assistant: 'approve {ref}' or 'refuse {ref} because ...'",
                          f"Without an answer the request expires after {self.timeout_min} minutes."])
        e = html.escape
        table = "".join(f"<tr><td style='padding:4px 12px 4px 0;color:#666'>{e(k)}</td><td><b>{e(str(v))}</b></td></tr>"
                        for k, v in rows)
        checks = "".join(f"<li>{e(f)}</li>" for f in x["facts"]) + "".join(
            f"<li style='color:#b3261e'><b>Warning:</b> {e(w)}</li>" for w in x["warnings"])
        btn = ("display:inline-block;padding:10px 18px;border-radius:8px;color:#fff;text-decoration:none;"
               "font-weight:bold;margin-right:8px")
        body = (f"<div style='font-family:Arial,sans-serif;max-width:560px'>"
                f"<h2 style='margin:0 0 8px'>Approval needed: {e(ref)}</h2>"
                f"<p>A customer asked the ParkWise assistant for a reservation.</p><table>{table}</table>"
                f"<h3>Checks</h3><ul>{checks}</ul>"
                f"<p style='background:#f1f3f4;padding:10px;border-radius:8px'><b>Assistant's note:</b> "
                f"{e(x['assessment'])}</p>"
                f"<p><a href='{e(link)}' style='{btn};background:#2f9e5b'>Review and approve</a>"
                f"<a href='{e(link)}&amp;action=refuse' style='{btn};background:#d64933'>Refuse</a></p>"
                f"<p style='color:#666;font-size:12px'>Or write 'approve {e(ref)}' / 'refuse {e(ref)} because ...' to "
                f"the admin assistant. Without an answer the request expires after {self.timeout_min} minutes.</p></div>")
        return {**x, "email": Email(self.admin_email, subject, text, body)}

    def _send_email(self, x: dict) -> dict:
        status = self.mailer.send(x["email"])
        self.store.set_delivery(x["reference"], x["assessment"], status)
        return {"reference": x["reference"], "email_status": status, "assessment": x["assessment"],
                "subject": x["email"].subject}

    # ================================================ administrator -> admin agent
    def decide(self, decision: AdminDecision) -> DecisionResult:
        ref = decision.reference.upper()
        req = self.store.get(ref)
        if req is None:
            return DecisionResult(False, f"There is no request {ref}.")
        if req["status"] != "pending":
            return DecisionResult(False, f"{ref} was already {req['status']} ({req['decided_by']}).", req)
        res = req["reservation"]
        allow = {res.get("name"), res.get("surname"), res.get("car_plate")} - {None}
        reason = self.guard.check_output(decision.reason, allow=allow).masked_text if decision.reason else None
        updated = self.store.decide(ref, decision.action, reason, decision.decided_by)
        if updated is None:  # decided in the meantime by someone else
            return DecisionResult(False, f"{ref} was decided in the meantime.", self.store.get(ref))
        res = updated["reservation"]
        if decision.action == "approve":
            note = M.approved_message(updated["kind"], ref, res, self.base_url)
        else:
            note = M.refused_message(updated["kind"], ref, res, reason)
        self.store.notify(updated["session_id"], ref, note)
        log.info("Request %s %s by %s", ref, updated["status"], decision.decided_by)
        verb = "approved" if decision.action == "approve" else "refused"
        return DecisionResult(True, f"{ref} {verb}. The customer has been told in the chat"
                                    + (" and received the payment link." if verb == "approved" else "."), updated)

    def expire_stale(self) -> list[str]:
        """Expire requests nobody answered in time: the place is released and the user told."""
        expired = []
        for ref in self.store.stale(self.timeout_min):
            updated = self.store.decide(ref, "expire", "no answer from the administrator", "timeout")
            if updated:
                self.store.notify(updated["session_id"], ref,
                                  M.expired_message(updated["kind"], ref, updated["reservation"]))
                expired.append(ref)
                log.info("Request %s expired", ref)
        return expired

    # ------------------------------------------------------------- admin chat
    def pending_refs(self) -> list[str]:
        return [r["reference"] for r in self.store.list("pending")]

    def interpret(self, text: str) -> Command:
        """Rules first; the LLM only for messages the rules cannot read. The LLM sees masked text."""
        cmd = parse_command(text)
        if cmd is not None:
            return cmd
        if self.interpret_chain is None:
            return Command("unclear", source="none")
        pending = self.store.list("pending")
        lines = "\n".join(f"- {r['reference']}: {M.describe(r['kind'], r['reservation'])}" for r in pending) or "(none)"
        masked = self.guard.check_input(text).masked_text
        try:
            raw = self.interpret_chain.invoke({"pending": lines, "message": masked})
        except Exception as exc:
            log.error("Admin agent LLM failed: %s: %s", type(exc).__name__, exc)
            return Command("unclear", source="none")
        return parse_llm_json(raw, [r["reference"] for r in pending])

    def chat(self, admin_session: str, text: str) -> str:
        self.expire_stale()
        with self._lock:
            session = self._sessions.setdefault(admin_session, _AdminSession())
        if session.proposal is not None:
            yes = parse_yes_no(text)
            if yes is not None:
                proposal, session.proposal = session.proposal, None
                if not yes:
                    return "OK, nothing changed."
                return self._act(proposal)
            session.proposal = None  # a new instruction replaces the unconfirmed one
        cmd = self.interpret(text)
        if cmd.action == "list":
            return self._list_text()
        if cmd.action == "show":
            return self._details_text(cmd.reference)
        if cmd.action == "unclear":
            return "I'm not sure what you want me to do. " + HELP
        if cmd.source == "rules":
            return self._act(cmd)
        session.proposal = cmd  # LLM reading: the administrator confirms before anything changes
        what = "approve" if cmd.action == "approve" else "refuse"
        reason = f" with the reason: \"{cmd.reason}\"" if cmd.reason else ""
        return (f"I understood: **{what} {cmd.reference}** ({self._describe(cmd.reference)}){reason}. "
                "Shall I do it? (yes / no)")

    def _act(self, cmd: Command) -> str:
        return self.decide(AdminDecision(reference=cmd.reference, action=cmd.action, reason=cmd.reason,
                                         decided_by="admin_agent")).message

    def _describe(self, ref: str | None) -> str:
        req = self.store.get(ref) if ref else None
        return M.describe(req["kind"], req["reservation"]) if req else "unknown request"

    def _list_text(self) -> str:
        pending = self.store.list("pending")
        if not pending:
            return "No requests are waiting for approval."
        lines = [f"- **{r['reference']}**: {M.describe(r['kind'], r['reservation'])}, "
                 f"{r['reservation']['price_usd']:g} USD. Note: {r['assessment'] or 'being prepared'}" for r in pending]
        return f"{len(pending)} request(s) waiting for approval:\n" + "\n".join(lines)

    def _details_text(self, ref: str | None) -> str:
        req = self.store.get(ref) if ref else None
        if not req:
            return f"There is no request {ref}."
        res = req["reservation"]
        return (f"**{req['reference']}** ({req['status']}): {M.describe(req['kind'], res)} for {res['name']} "
                f"{res['surname']}, plate {res['car_plate']}, {res['price_usd']:g} USD.\n"
                f"Note: {req['assessment'] or '-'}" + (f"\nReason: {req['reason']}" if req["reason"] else ""))
