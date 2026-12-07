"""The messages exchanged by the two agents and the administrator, and the texts sent to the user.

    chatbot ──ApprovalRequest──► admin agent ──e-mail──► administrator
    chatbot ◄─UserNotification── admin agent ◄─AdminDecision── administrator (link, admin page, admin chat, API)

Every user-facing text that contains a price, a date or a payment link is built here by code, never by an LLM."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal["day_pass", "charging"]
Action = Literal["approve", "refuse"]


class ApprovalRequest(BaseModel):
    """Chatbot → admin agent: a reservation that needs the administrator's decision."""
    kind: Kind
    reservation_id: int
    reference: str
    session_id: str


class AdminDecision(BaseModel):
    """Administrator → admin agent."""
    reference: str
    action: Action
    reason: str | None = Field(default=None, max_length=500)
    decided_by: Literal["email_link", "admin_page", "admin_agent", "api"] = "api"


class UserNotification(BaseModel):
    """Admin agent → chatbot: delivered into the user's chat session."""
    session_id: str
    reference: str
    message: str


def reference_for(kind: str, rid: int) -> str:
    return ("DP-" if kind == "day_pass" else "CH-") + f"{rid:06d}"


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


def describe(kind: str, res: dict) -> str:
    """'day pass for Thursday 19 November 2026' / 'EV charging slot on Tuesday 17 November, 14:00-14:30'."""
    if kind == "day_pass":
        return f"day pass for {date.fromisoformat(res['pass_date']):%A %d %B %Y}"
    start, end = _ts(res["start_ts"]), _ts(res["end_ts"])
    return f"EV charging slot on {start:%A %d %B}, {start:%H:%M}-{end:%H:%M}"


def pending_message(kind: str, ref: str, res: dict) -> str:
    return (f"Thank you! I've sent your booking to the administrator for approval: {describe(kind, res)}. "
            f"Reference: {ref}. Status: waiting for approval.\n\n"
            "I'll tell you here as soon as they answer, and you will get the payment link then. "
            "Nothing has been charged. Never share card details in this chat.")


def approved_message(kind: str, ref: str, res: dict, base_url: str) -> str:
    base = base_url.rstrip("/")
    price = f"{res['price_usd']:g} USD"
    if kind == "day_pass":
        deadline = date.fromisoformat(res["pass_date"]) - timedelta(days=2)
        terms = f"Free cancellation until 23:59 on {deadline:%d %B %Y}."
    else:
        terms = ("Free cancellation up to 2 hours before the slot. If you arrive more than 15 minutes late, "
                 "the slot is released without refund.")
        price += f", charger {res['charger_id']}"
    return (f"Good news: the administrator approved your {describe(kind, res)} ({ref}, {price}). "
            f"Status: awaiting payment.\n\nPlease pay here: {base}/pay/{kind}/{res['reservation_id']}\n\n"
            f"{terms} Never share card details in this chat.")


def refused_message(kind: str, ref: str, res: dict, reason: str | None) -> str:
    why = f" Reason: {reason.strip().rstrip('.')}." if reason and reason.strip() else ""
    return (f"Sorry, the administrator could not approve your {describe(kind, res)} ({ref}).{why} "
            "Nothing was charged and the place has been released. I can help you book another date or time.")


def expired_message(kind: str, ref: str, res: dict) -> str:
    return (f"Your booking request {ref} ({describe(kind, res)}) has expired because the administrator could not "
            "answer in time. Nothing was charged. You can ask me to book it again.")
