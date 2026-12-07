"""Rule-based intent router: static (RAG), dynamic (SQL + RAG) or booking.

Rules are fast, free and explainable, and routing accuracy is measured in the evaluation."""
from __future__ import annotations

import re

_BOOK_VERB = r"\b(book|reserve|reservation|booking)\b"
_BOOK_DESIRE = re.compile(
    r"\b(i'?d like to|i would like to|i want to|i wanna|i need to|let me|can you|could you|would you|please|help me)"
    r"\b.{0,25}" + _BOOK_VERB + r"|^\s*(book|reserve)\b|\bbook me\b|\breserve me\b|\bmake a (booking|reservation)\b"
    r"|\b(new|start a) (booking|reservation)\b", re.I)
_BOOK_OBJECT_DAY = re.compile(r"\bday[- ]?pass(es)?\b|\b(24|twenty[- ]four)[- ]hours? (pass|parking)\b", re.I)
_BOOK_OBJECT_CHARGE = re.compile(r"\b(charg\w*|ev|electric|plug)\b", re.I)

_PRICE = re.compile(
    r"\bhow much\b|\bprices?\b|\bcosts?\b|\bfees?\b|\bcheaper\b|\btariffs?\b|\bowe\b|\brates?\b|"
    r"\bwhat (do|will|would|should|did) i (pay|owe)\b|\btotal (cost|price)\b|\bin usd\b", re.I)
_AVAIL = re.compile(r"\b(free|available|availability|vacant|left|sold out|full)\b", re.I)
_RESOURCE = re.compile(r"\b(spaces?|spots?|places?|chargers?|charging|day[- ]?pass(es)?|bays?|parking|car park|room)\b", re.I)
_COUNT = re.compile(r"\bhow many\b|\bcapacity\b|\bnumber of\b", re.I)
_LIMIT = re.compile(r"\b(maximum|max|minimum|min|longest|limit)\b.{0,30}\bcharg|\bcharg\w*.{0,30}\b(maximum|max|limit|longest)\b", re.I)
_HOURS = re.compile(r"\b(open(ing)? hours?|working hours|are you open|is it open|closing time|open (now|today|at))\b", re.I)


def booking_type(text: str) -> str | None:
    if _BOOK_OBJECT_DAY.search(text):
        return "day_pass"
    if _BOOK_OBJECT_CHARGE.search(text):
        return "charging"
    return None


_INFO_QUESTION = re.compile(r"^\s*(what|how|do|does|did|is|are|when|where|which|why|who|should|must)\b", re.I)
_ASK_ASSISTANT = re.compile(r"\b(can|could|would|will) you\b", re.I)


def wants_booking(text: str) -> bool:
    """A request to book ('book me a charger'), not a question about booking ('do I need to book?')."""
    if _INFO_QUESTION.match(text) and not _ASK_ASSISTANT.search(text):
        return False
    return bool(_BOOK_DESIRE.search(text))


def classify(text: str) -> str:
    t = text.strip()
    if wants_booking(t):
        return "booking"
    if re.match(r"\s*why\b", t, re.I):
        return "static"
    if _PRICE.search(t) or _COUNT.search(t) or _LIMIT.search(t) or _HOURS.search(t):
        return "dynamic"
    if _AVAIL.search(t) and _RESOURCE.search(t):
        return "dynamic"
    return "static"
