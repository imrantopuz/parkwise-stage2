"""Understanding the administrator's messages: clear commands by rules, anything else by the LLM.

Rules handle the forms the e-mail and the admin page suggest ("approve DP-000123",
"refuse CH-000045 because the slot is reserved for maintenance", "list"). They only fire when the
message is unambiguous; everything else goes to the LLM, whose answer is validated and must be confirmed
by the administrator before anything changes."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

CommandAction = Literal["approve", "refuse", "list", "show", "unclear"]
LLM_ACTIONS = ("approve", "refuse", "list", "show")
REF = re.compile(r"\b(DP|CH)[-\s]?0*(\d{1,6})\b", re.I)
_APPROVE = re.compile(r"^(?:please\s+)?(approve[ds]?|accept(?:ed)?|confirm(?:ed)?|allow(?:ed)?)\b", re.I)
_REFUSE = re.compile(r"^(?:please\s+)?(refuse[ds]?|reject(?:ed)?|decline[ds]?|deny|denied)\b", re.I)
_LIST = re.compile(r"^\s*(list|pending|requests|show (?:all|pending|requests)|what(?:'s| is) pending)\b", re.I)
_SHOW = re.compile(r"^\s*(show|details?|info)\b", re.I)
_APPROVE_DOUBT = re.compile(r"\b(no|not|don'?t|do not|never|refuse|reject|decline|deny|actually|but|wait)\b", re.I)
_REFUSE_DOUBT = re.compile(r"\bapprov", re.I)
_REASON_LEAD = re.compile(r"^[\s,.:;\-–]*(?:because|reason\s*:?|as|since|due to)?\s*", re.I)


@dataclass
class Command:
    action: CommandAction
    reference: str | None = None
    reason: str | None = None
    source: Literal["rules", "llm", "none"] = "rules"


def normalize_reference(text: str) -> str | None:
    m = REF.search(text or "")
    return f"{m.group(1).upper()}-{int(m.group(2)):06d}" if m else None


def parse_command(text: str) -> Command | None:
    """A clear command, or None when the rules cannot tell (then the LLM is asked)."""
    t = text.strip()
    refs = {normalize_reference(m.group(0)) for m in REF.finditer(t)}
    if _LIST.match(t) and not refs:
        return Command("list")
    if len(refs) != 1:
        return None
    ref = refs.pop()
    for pattern, action in ((_APPROVE, "approve"), (_REFUSE, "refuse"), (_SHOW, "show")):
        if pattern.match(t):
            after = t[REF.search(t).end():]
            reason = _REASON_LEAD.sub("", after, count=1).strip() or None
            if action == "approve" and _APPROVE_DOUBT.search(t):
                return None  # "approve DP-1 ... actually no, refuse it": leave it to the LLM and a confirmation
            if action == "refuse" and _REFUSE_DOUBT.search(t):
                return None
            return Command(action, ref, reason if action == "refuse" else None)
    return None


INTERPRET_PROMPT = """You help the administrator of a car park decide on reservation requests.
Read the ADMIN MESSAGE and decide what the administrator wants.

PENDING REQUESTS:
{pending}

Answer with ONE JSON object and nothing else:
{{"action": "approve" | "refuse" | "list" | "show" | "unclear", "reference": "<a reference from the list or null>", "reason": "<the reason for a refusal, in words the customer can read, or null>"}}

Rules:
- "approve" or "refuse" only if the message clearly asks for that one action on exactly one request. Otherwise "unclear".
- A message that asks for several requests at once, or for different actions, is "unclear".
- The reference must be one of the PENDING REQUESTS, matched by its reference, type, date or time. Names and number plates are hidden from you, so a request named by a person is "unclear". If there is exactly one pending request and the message clearly refers to it, use its reference.
- If the administrator changes their mind within the message, follow the final instruction.
- "list" when the administrator asks what is waiting; "show" when they ask about one request.

ADMIN MESSAGE: {message}"""


def parse_llm_json(raw: str, pending_refs: list[str]) -> Command:
    """Validate the LLM's JSON. Anything malformed or pointing to an unknown request becomes 'unclear'."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    action = str(data.get("action", "unclear")).lower()
    if action not in LLM_ACTIONS:
        return Command("unclear", source="llm")
    if action == "list":
        return Command("list", source="llm")
    ref = normalize_reference(str(data.get("reference") or ""))
    if ref is None and len(pending_refs) == 1:
        ref = pending_refs[0]
    if ref not in pending_refs:
        return Command("unclear", source="llm")
    reason = data.get("reason") if action == "refuse" else None
    reason = str(reason).strip()[:300] if reason and str(reason).lower() not in ("null", "none") else None
    return Command(action, ref, reason, source="llm")
