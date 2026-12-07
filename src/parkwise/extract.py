"""Deterministic extraction of durations, dates, times, plates and names from user text.

Small local LLMs are unreliable with arithmetic and date maths, so anything that ends up
in a price or a booking is parsed here and validated in code."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, time, timedelta

# --------------------------------------------------------------------------- #
# Durations
# --------------------------------------------------------------------------- #
_WORD_NUM = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty": 40, "forty-five": 45, "forty five": 45, "sixty": 60, "ninety": 90,
}
_NUM = r"\d+(?:[.,]\d+)?|half an?|forty[- ]five|" + "|".join(
    sorted((w for w in _WORD_NUM if w not in ("forty-five", "forty five")), key=len, reverse=True)
)
_QTY_UNIT = re.compile(
    rf"(?:(?<![\w.])|(?<=[a-z])(?=\d))(?P<num>{_NUM})\s*-?\s*(?P<unit>hours?|hrs?|minutes?|mins?|days?|h|m)(?![a-z])", re.I
)
_CLAUSE_BREAK = re.compile(r"[,.;!?]|\bthen\b|\band\b|\bbut\b|\bincluding\b", re.I)


@dataclass
class Duration:
    minutes: float
    start: int
    end: int
    role: str = "unknown"  # parking | total | charging | overstay | unknown


def _to_number(raw: str) -> float | None:
    raw = raw.lower().strip()
    if raw.startswith("half"):
        return 0.5
    if raw[0].isdigit():
        return float(raw.replace(",", "."))
    return float(_WORD_NUM[raw]) if raw in _WORD_NUM else None


def find_durations(text: str) -> list[Duration]:
    raw: list[Duration] = []
    for m in _QTY_UNIT.finditer(text):
        num_s, unit = m.group("num"), m.group("unit").lower()
        if unit in ("h", "m") and not num_s[0].isdigit():
            continue  # "I am" must not become 1 minute
        if unit.startswith("d") and re.match(r"[- ]?pass", text[m.end():], re.I):
            continue  # "a day pass" is a product, not a duration
        n = _to_number(num_s)
        if n is None:
            continue
        if unit.startswith("d"):
            minutes = n * 1440
        elif unit.startswith("h"):
            minutes = n * 60
            if re.match(r"\s*and a half\b", text[m.end():], re.I):
                minutes += 30
        else:
            minutes = n
        raw.append(Duration(minutes, m.start(), m.end()))

    merged: list[Duration] = []  # "2 hours and 10 minutes" / "2h10m" -> one duration
    for d in raw:
        if merged:
            prev = merged[-1]
            gap = text[prev.end:d.start]
            prev_is_hours = re.search(r"(hours?|hrs?|h)$", text[prev.start:prev.end], re.I)
            this_is_min = re.search(r"(minutes?|mins?|m)$", text[d.start:d.end], re.I)
            if prev_is_hours and this_is_min and re.fullmatch(r"\s*(and\s+)?", gap, re.I):
                merged[-1] = Duration(prev.minutes + d.minutes, prev.start, d.end)
                continue
        merged.append(d)

    for d in merged:
        d.role = _duration_role(text, d)
    return merged


def _duration_role(text: str, d: Duration) -> str:
    low = text.lower()
    before = low[max(0, d.start - 60):d.start]
    breaks = list(_CLAUSE_BREAK.finditer(before))
    clause = before[breaks[-1].end():] if breaks else before
    after = low[d.end:d.end + 30]

    if re.match(r"\s*(late|over\s?stay|too long|over the slot)", after) or re.search(r"over\s?stay|\blate\b", clause):
        return "overstay"
    if "charg" in clause or re.match(r"\s*(of\s+)?(ev\s+)?charg", after):
        return "charging"
    if re.match(r"\s*(in total|total|altogether|overall)", after) or re.search(r"\btotal\b", clause):
        return "total"
    if "park" in clause or re.match(r"\s*(of\s+)?parking", after):
        return "parking"
    return "unknown"


# --------------------------------------------------------------------------- #
# Dates and times
# --------------------------------------------------------------------------- #
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MON_RE = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"


def parse_date(text: str, today: date) -> date | None:
    low = text.lower()
    if re.search(r"\bday after tomorrow\b", low):
        return today + timedelta(days=2)
    if re.search(r"\btomorrow\b", low):
        return today + timedelta(days=1)
    if re.search(r"\b(today|tonight|this (morning|afternoon|evening))\b", low):
        return today
    if re.search(r"\byesterday\b", low):
        return today - timedelta(days=1)
    if m := re.search(r"\bin (\d{1,2}) days?\b", low):
        return today + timedelta(days=int(m.group(1)))
    if m := re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", low):
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if m := re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{2,4})\b", low):
        y = int(m.group(3))
        return _safe_date(y + 2000 if y < 100 else y, int(m.group(2)), int(m.group(1)))
    if m := re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON_RE}(?:\s+(\d{{4}}))?", low):
        return _safe_date(int(m.group(3) or today.year), _MONTHS[m.group(2)], int(m.group(1)))
    if m := re.search(rf"\b{_MON_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?", low):
        return _safe_date(int(m.group(3) or today.year), _MONTHS[m.group(1)], int(m.group(2)))
    if m := re.search(r"\b(next|this|coming|on)?\s*(" + "|".join(_WEEKDAYS) + r")\b", low):
        wd = _WEEKDAYS.index(m.group(2))
        ahead = (wd - today.weekday()) % 7
        if m.group(1) == "next" and ahead == 0:
            ahead = 7
        return today + timedelta(days=ahead)
    return None


def _safe_date(y: int, mo: int, d: int) -> date | None:
    try:
        return date(y, mo, d)
    except ValueError:
        return None


_TIME_RE = r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?"


def _mk_time(h: str, m: str | None, ampm: str | None) -> time | None:
    hour, minute = int(h), int(m or 0)
    if ampm:
        ampm = ampm.replace(".", "")
        if hour == 12:
            hour = 0
        if ampm == "pm":
            hour += 12
    if hour == 24 and minute == 0:
        hour = 0
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return time(hour, minute)
    return None


def parse_time_range(text: str) -> tuple[time, time] | None:
    low = text.lower()
    m = re.search(rf"\b(?:from|between)\s+{_TIME_RE}\s*(?:-|–|to|and|until|till)\s*{_TIME_RE}", low) or \
        re.search(r"\b(\d{1,2})[:.](\d{2})\s*()(?:-|–|to|until|till)\s*(\d{1,2})[:.](\d{2})\s*()", low)
    if not m:
        return None
    g = m.groups()
    start, end = _mk_time(g[0], g[1], g[2] or g[5]), _mk_time(g[3], g[4], g[5])
    return (start, end) if start and end else None


def parse_time(text: str) -> time | None:
    if rng := parse_time_range(text):
        return rng[0]
    low = text.lower()
    for pattern in (r"\b(\d{1,2})[:.](\d{2})\s*(am|pm|a\.m\.|p\.m\.)?(?!\d)",
                    r"\b(\d{1,2})()\s*(am|pm|a\.m\.|p\.m\.)",
                    r"\bat\s+(\d{1,2})()()\b(?!\s*(?:h|hours?|min|minutes?|%|usd|days?)\b)"):
        if m := re.search(pattern, low):
            t = _mk_time(m.group(1), m.group(2) or None, m.group(3) or None)
            if t:
                return t
    if re.search(r"\bnoon\b|\bmidday\b", low):
        return time(12, 0)
    return None


# --------------------------------------------------------------------------- #
# Plates, names, yes/no, after-charge action
# --------------------------------------------------------------------------- #
_PLATE_RE = re.compile(r"(?<![\w])(0[1-9]|[1-7]\d|8[01])\s*([A-Z]{1,3})\s*(\d{2,4})(?![\w])")
PLATE_PATTERN = r"\b(?:0[1-9]|[1-7]\d|8[01])\s?[A-Z]{1,3}\s?\d{2,4}\b"


def _valid_plate_parts(letters: str, digits: str) -> bool:
    n_l, n_d = len(letters), len(digits)
    return (n_l == 1 and n_d == 4) or (n_l == 2 and n_d in (3, 4)) or (n_l == 3 and n_d in (2, 3))


_PLATE_STOP = {"OR", "ON", "AT", "TO", "IN", "AM", "PM", "AND", "MIN", "USD", "KW", "AN", "A", "I", "OF", "BY", "UP",
               "AS", "IS", "IT", "H", "M", "KM", "TL", "EUR", "FOR", "THE", "ARE", "NOV", "DEC", "JAN", "FEB", "MAR",
               "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "P", "E", "D", "L", "C", "B"}


def find_plates(text: str) -> list[tuple[int, int]]:
    """Spans of valid Turkish plates (letters/digits combination checked, common words excluded)."""
    up = text.upper()
    spans = []
    for m in _PLATE_RE.finditer(up):
        _, letters, digits = m.groups()
        if _valid_plate_parts(letters, digits) and letters not in _PLATE_STOP:
            spans.append((m.start(), m.end()))
    return spans


def parse_plate(text: str) -> str | None:
    """Return a normalised Turkish plate ('34 ABC 123') or None."""
    trans = str.maketrans({"ı": "I", "i": "I", "ş": "S", "ğ": "G", "ü": "U", "ö": "O", "ç": "C"})
    up = text.translate(trans).upper()
    for m in _PLATE_RE.finditer(up):
        prov, letters, digits = m.groups()
        if _valid_plate_parts(letters, digits):
            return f"{prov} {letters} {digits}"
    return None


_NAME_TOKEN = re.compile(r"^[^\W\d_]+(?:[-'][^\W\d_]+)*$", re.UNICODE)
_NOT_NAMES = {"yes", "no", "ok", "okay", "hi", "hello", "book", "please", "thanks", "thank", "day", "pass",
              "charger", "charging", "tomorrow", "today", "cancel", "stop"}


def parse_name(text: str, awaiting: bool) -> tuple[str, str | None] | None:
    """Return (first name(s), surname or None). Free text is only accepted when the bot asked for a name."""
    t = text.strip().rstrip(".!")
    m = re.search(r"\b(?:my name is|name is|i am|i'm|this is)\s+(.+)$", t, re.I)
    if m:
        t = re.split(r"[,.;]| and | plate", m.group(1), maxsplit=1, flags=re.I)[0]
    elif not awaiting:
        return None
    tokens = t.split()
    if not 1 <= len(tokens) <= 4 or not all(_NAME_TOKEN.match(tok) for tok in tokens):
        return None
    if any(tok.lower() in _NOT_NAMES or tok.lower() in _WEEKDAYS or tok.lower()[:3] in _MONTHS for tok in tokens):
        return None
    tokens = [tok[:1].upper() + tok[1:] for tok in tokens]
    if len(tokens) == 1:
        return tokens[0], None
    return " ".join(tokens[:-1]), tokens[-1]


def parse_yes_no(text: str) -> bool | None:
    low = text.lower().strip()
    if re.match(r"^(no|n|nope|nah|don'?t|do not|wrong|not correct|cancel)\b", low):
        return False
    if re.match(r"^(yes|y|yeah|yep|yup|sure|ok|okay|confirm|confirmed|correct|right|go ahead|please do|do it)\b", low):
        return True
    return None


def parse_after_charge_action(text: str, awaiting: bool) -> str | None:
    low = text.lower()
    if "valet" in low or (awaiting and re.fullmatch(r"\s*3\s*", low)):
        return "valet"
    if re.search(r"\b(move|self[_ -]?move|myself|normal space|standard space|park (it )?(somewhere|elsewhere))\b", low) \
            or (awaiting and re.fullmatch(r"\s*2\s*", low)):
        return "self_move"
    if re.search(r"\b(exit|leave|drive (away|off|out)|go home)\b", low) or (awaiting and re.fullmatch(r"\s*1\s*", low)):
        return "exit"
    return None


def mentions_subscriber(text: str) -> bool | None:
    low = text.lower()
    if re.search(r"not an? subscriber|non-?subscriber|no subscription|(don'?t|do not) have a subscription", low):
        return False
    if re.search(r"\b(i'?m|i am|as an?|being an?|i have an?)\s+(\w+\s+)?(subscriber|subscription)", low):
        return True
    return None
