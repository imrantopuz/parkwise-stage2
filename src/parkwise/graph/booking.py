"""Slot-filling reservation flow for day passes and EV charging slots.

Fully deterministic: every value is parsed and validated in code, so no booking detail is
ever sent to an LLM. The flow state lives in the session store (one entry per session).
A confirmed booking is created as 'pending_approval' and handed to the admin agent (Stage 2)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from parkwise.db.repository import BookingError, ParkingRepository
from parkwise.extract import (
    find_durations,
    parse_after_charge_action,
    parse_date,
    parse_name,
    parse_plate,
    parse_time,
    parse_time_range,
    parse_yes_no,
)
from parkwise.graph.router import booking_type
from parkwise.hitl.messages import pending_message, reference_for
from parkwise.pricing import fmt_usd

DAY_PASS_FIELDS = ["name", "surname", "car_plate", "date"]
CHARGING_FIELDS = ["name", "surname", "car_plate", "date", "start_time", "minutes", "after_charge_action"]
ACTION_LABELS = {"exit": "exit the car park", "self_move": "move the car yourself to a standard space",
                 "valet": "valet (staff move your car)"}
ABORT = re.compile(r"^\s*(cancel|stop|abort|quit|never ?mind|forget it|start over)\b", re.I)

PROMPTS = {
    "type": "Would you like to book a **day pass** (24 h of guaranteed parking) or an **EV charging slot**?",
    "name": "What is your first name and surname?",
    "surname": "Thanks. And your surname?",
    "car_plate": "What is your car's number plate? (Turkish format, e.g. 34 ABC 123)",
    "date": "Which date would you like to book? (e.g. tomorrow, 20 November, 2026-11-20)",
    "start_time": "What time should charging start? Slots start on the hour or half hour (e.g. 14:00 or 14:30).",
    "minutes": "How long do you want to charge: 30 or 60 minutes?",
    "after_charge_action": ("When charging ends, would you like to: 1) exit the car park, 2) move the car yourself to "
                            "a standard space, or 3) use the valet service (staff move your car, fee applies)?"),
}


@dataclass
class BookingReply:
    booking: dict | None  # None = flow finished or aborted
    message: str
    created: dict | None = None


class BookingFlow:
    def __init__(self, repo: ParkingRepository, public_base_url: str):
        self.repo = repo
        self.base_url = public_base_url.rstrip("/")

    # ----------------------------------------------------------------- entry
    def step(self, booking: dict | None, text: str) -> BookingReply:
        if booking and ABORT.match(text):
            return BookingReply(None, "OK, I've cancelled this booking request. Nothing was reserved.")
        b = dict(booking or {"type": None, "awaiting": None, "errors": 0})

        if b.get("awaiting") == "confirm":
            return self._confirm(b, text)

        if not b.get("type"):
            b["type"] = booking_type(text)
            if not b["type"]:
                b["awaiting"] = "type"
                return BookingReply(b, PROMPTS["type"])

        notes = self._absorb(b, text)
        missing = self._next_missing(b)
        if missing:
            b["awaiting"] = missing
            prefix = " ".join(notes)
            return BookingReply(b, (prefix + " " if prefix else "") + PROMPTS[missing])
        b["awaiting"] = "confirm"
        return BookingReply(b, " ".join(notes + [self._summary(b)]).strip())

    # ------------------------------------------------------------- extraction
    def _fields(self, b: dict) -> list[str]:
        return DAY_PASS_FIELDS if b["type"] == "day_pass" else CHARGING_FIELDS

    def _next_missing(self, b: dict) -> str | None:
        return next((f for f in self._fields(b) if not b.get(f)), None)

    def _absorb(self, b: dict, text: str) -> list[str]:
        """Extract every field we can from the message; return validation notes."""
        notes: list[str] = []
        awaiting = b.get("awaiting")
        today, now = self.repo.clock.today(), self.repo.clock.now()

        # name / surname (free text only if the message is not a date, time or plate)
        other_value = bool(parse_date(text, today) or parse_time(text) or parse_plate(text) or find_durations(text))
        if awaiting == "surname" and not other_value:
            parsed = parse_name(text, awaiting=True)
            if parsed:
                b["surname"] = parsed[1] or parsed[0]
        elif not b.get("name"):
            parsed = parse_name(text, awaiting=awaiting == "name" and not other_value)
            if parsed:
                b["name"], b["surname"] = parsed[0], parsed[1] or b.get("surname")
            elif awaiting == "name" and not other_value:
                notes.append("Sorry, I didn't catch a name.")

        # plate
        if not b.get("car_plate") and (awaiting == "car_plate" or re.search(r"\bplate\b", text, re.I)):
            plate = parse_plate(text)
            if plate:
                b["car_plate"] = plate
            elif awaiting == "car_plate":
                notes.append("That doesn't look like a valid Turkish number plate.")

        # date
        if awaiting in ("date", "type", None, "name", "car_plate") or not b.get("date"):
            d = parse_date(text, today)
            if d:
                problem = self._check_date(b, d, today)
                if problem:
                    notes.append(problem)
                    b.pop("date", None)
                else:
                    b["date"] = d.isoformat()
            elif awaiting == "date":
                notes.append("Sorry, I couldn't read that date.")

        if b["type"] == "charging":
            rng = parse_time_range(text)
            t = rng[0] if rng else parse_time(text)
            if t and (awaiting in ("start_time", "date") or not b.get("start_time") or rng):
                if t.minute not in (0, 30):
                    notes.append("Charging slots start on the hour or half hour.")
                else:
                    b["start_time"] = t.strftime("%H:%M")
            elif awaiting == "start_time":
                notes.append("Sorry, I couldn't read that time.")

            minutes = None
            if rng:
                minutes = (datetime.combine(today, rng[1]) - datetime.combine(today, rng[0])).seconds // 60
            else:
                durs = [d for d in find_durations(text) if d.role in ("charging", "unknown", "parking")]
                if durs:
                    minutes = durs[0].minutes
                elif awaiting == "minutes" and re.fullmatch(r"\s*(30|60)\s*", text):
                    minutes = int(text)
            if minutes:
                if minutes > 60:
                    notes.append(f"Charging can be booked for at most 60 minutes ({int(minutes)} minutes requested). "
                                 "Please choose 30 or 60 minutes.")
                    b.pop("minutes", None)
                elif minutes not in (30, 60):
                    notes.append("Charging is booked in 30-minute blocks: 30 or 60 minutes.")
                else:
                    b["minutes"] = int(minutes)
            elif awaiting == "minutes":
                notes.append("Please answer 30 or 60 minutes.")

            action = parse_after_charge_action(text, awaiting=awaiting == "after_charge_action")
            if action:
                b["after_charge_action"] = action
            elif awaiting == "after_charge_action":
                notes.append("Please choose 1, 2 or 3.")

            notes += self._check_slot(b, now)
        return notes

    def _check_date(self, b: dict, d: date, today: date) -> str | None:
        if d < today:
            return f"{d:%d %B %Y} is in the past. Please choose today or a future date."
        rules = self.repo.rules()
        key = "day_pass_booking_horizon_days" if b["type"] == "day_pass" else "charging_booking_horizon_days"
        horizon = int(rules.get(key, 60))
        if d > today + timedelta(days=horizon):
            return f"Bookings can be made up to {horizon} days ahead."
        if b["type"] == "day_pass" and self.repo.day_passes_left(d) == 0:
            return f"Day passes for {d:%A %d %B} are sold out. Please choose another date."
        return None

    def _check_slot(self, b: dict, now: datetime) -> list[str]:
        if not (b.get("date") and b.get("start_time") and b.get("minutes")):
            return []
        start = datetime.combine(date.fromisoformat(b["date"]), time.fromisoformat(b["start_time"]))
        if start < now:
            b.pop("start_time")
            return ["That start time has already passed."]
        end = start + timedelta(minutes=b["minutes"])
        if self.repo.free_chargers(start, end) == 0:
            alternatives = self.repo.next_free_slots(start, b["minutes"])
            b.pop("start_time")
            alt = ", ".join(a.strftime("%H:%M" if a.date() == start.date() else "%a %d %b %H:%M") for a in alternatives)
            return [f"All chargers are booked at {start:%H:%M} on {start:%d %B}."
                    + (f" Free start times nearby: {alt}." if alt else "")]
        return []

    # --------------------------------------------------------------- confirm
    def _summary(self, b: dict) -> str:
        d = date.fromisoformat(b["date"])
        lines = ["Here is your booking summary:",
                 f"- Type: {'Day pass' if b['type'] == 'day_pass' else 'EV charging slot'}",
                 f"- Name: {b['name']} {b['surname']}",
                 f"- Number plate: {b['car_plate']}",
                 f"- Date: {d:%A %d %B %Y}"]
        rates = self.repo.rates()
        if b["type"] == "day_pass":
            lines.append(f"- Price: {fmt_usd(rates.day_pass_price)} for 24 hours from entry (you must enter on this date)")
        else:
            blocks = b["minutes"] // rates.charge_block_min
            price = blocks * rates.charge_price_per_block + (rates.valet_fee if b["after_charge_action"] == "valet" else 0)
            lines += [f"- Time: {b['start_time']} for {b['minutes']} minutes",
                      f"- After charging: {ACTION_LABELS[b['after_charge_action']]}",
                      f"- Price: {fmt_usd(price)}" + (" (incl. valet)" if b["after_charge_action"] == "valet" else "")
                      + "; subscriber discounts are applied automatically at payment"]
            if b["after_charge_action"] == "self_move":
                lines.append("- Note: a standard space after charging is not guaranteed if the car park is closed to "
                             "walk-in visitors at that time; in that case you will need to exit.")
        lines.append("\nDo you want me to confirm this booking? (yes / no)")
        return "\n".join(lines)

    def _confirm(self, b: dict, text: str) -> BookingReply:
        answer = parse_yes_no(text)
        if answer is None:
            return BookingReply(b, "Please answer yes to confirm the booking, or no to discard it.")
        if not answer:
            return BookingReply(None, "No problem, I've discarded the booking. Nothing was reserved.")
        d = date.fromisoformat(b["date"])
        try:
            if b["type"] == "day_pass":
                res = self.repo.create_day_pass(b["name"], b["surname"], b["car_plate"], d)
            else:
                start = datetime.combine(d, time.fromisoformat(b["start_time"]))
                res = self.repo.create_charging(b["name"], b["surname"], b["car_plate"], start,
                                                b["minutes"] // 30, b["after_charge_action"])
        except BookingError as exc:
            b["awaiting"] = "date" if str(exc) == "sold_out" else "start_time"
            b.pop("date" if str(exc) == "sold_out" else "start_time", None)
            reason = {"sold_out": "day passes for that date just sold out",
                      "no_charger": "that charging slot was just taken",
                      "duplicate": "this plate already has a day pass for that date"}.get(str(exc), str(exc))
            return BookingReply(b, f"Sorry, {reason}. {PROMPTS[b['awaiting']]}")
        # Stage 2: the reservation now waits for the administrator (status pending_approval); the payment
        # link is sent only after approval (see parkwise.hitl).
        ref = reference_for(res["kind"], res["id"])
        row = self.repo.get_reservation(res["kind"], res["id"])
        created = {"reference": ref, **{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in res.items()}}
        return BookingReply(None, pending_message(res["kind"], ref, row), created=created)
