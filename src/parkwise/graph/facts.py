"""Turn a dynamic question into exact FACT lines from SQL (prices, rules, live availability).

The LLM only phrases the answer; every number it may use is computed here."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from parkwise.db.repository import ParkingRepository
from parkwise.extract import find_durations, mentions_subscriber, parse_date, parse_time, parse_time_range
from parkwise.pricing import Quote, build_quote, fmt_usd


@dataclass
class FactResult:
    facts: list[str] = field(default_factory=list)
    quote: Quote | None = None
    values: dict = field(default_factory=dict)  # machine-readable numbers (used by evaluation)


def core_facts(repo: ParkingRepository) -> tuple[list[str], dict]:
    rules, rates, cap = repo.rules(), repo.rates(), repo.capacity()
    tiers = ", ".join(
        f"hour {r.from_hour} = {fmt_usd(r.price_per_hour)}" if r.to_hour == r.from_hour
        else f"each hour from hour {r.from_hour} = {fmt_usd(r.price_per_hour)}"
        for r in rates.tariff
    )
    max_min = rates.charge_max_blocks * rates.charge_block_min
    hours = repo.working_hours()
    open_247 = all(o == "00:00" and c == "24:00" for _, o, c in hours)
    facts = [
        f"Hourly parking for non-subscribers, paid at exit, every started hour billed as a full hour: {tiers}.",
        "Subscribers: parking is included in their monthly subscription, which is charged automatically to their card.",
        f"Day pass (non-subscribers, booked and paid in advance): {fmt_usd(rates.day_pass_price)} for "
        f"{rates.day_pass_hours} hours from entry; after that hourly rates apply again from hour 1. "
        f"Maximum {rules['day_pass_daily_quota']} day passes per date.",
        f"EV charging must be booked: {rates.charge_block_min}-minute blocks, maximum {max_min} minutes "
        f"({rates.charge_max_blocks} blocks) per booking, {fmt_usd(rates.charge_price_per_block)} per block "
        f"({fmt_usd(rates.charge_price_per_block * rates.subscriber_charge_discount)} per block for subscribers). "
        f"Charging time is not billed as parking.",
        f"Valet after charging: {fmt_usd(rates.valet_fee)}. Overstay on a charger: {fmt_usd(rates.overstay_penalty_per_block)} "
        f"per started {rates.overstay_block_min} minutes (penalty only, no parking fee for that time).",
        f"Capacity: {cap['total']} parking spaces in total on 4 floors ({cap.get('standard', 0)} standard, "
        f"{cap.get('disabled', 0)} accessible for disabled drivers, {cap.get('long', 0)} long-vehicle) "
        f"plus {cap.get('ev', 0)} EV charging bays with {cap['chargers']} chargers. "
        f"{rules['subscriber_reserved_spaces']} standard spaces are always held for subscribers.",
        "Opening hours: open 24 hours a day, 7 days a week." if open_247
        else "Opening hours: " + "; ".join(f"{d} {o}-{c}" for d, o, c in hours),
    ]
    values = {
        "day_pass_price": rates.day_pass_price, "day_pass_daily_quota": int(rules["day_pass_daily_quota"]),
        "chargers": cap["chargers"], "disabled": cap.get("disabled", 0), "total_capacity": cap["total"],
        "max_charging_minutes": max_min, "valet_fee": rates.valet_fee,
    }
    return facts, values


_AVAIL = re.compile(r"\b(free|available|availability|vacant|left|sold out|full|spots?|room)\b", re.I)
_CHARGER = re.compile(r"\b(charg\w*|ev|electric)\b", re.I)
_DAY_PASS = re.compile(r"\bday[- ]?pass(es)?\b", re.I)


def availability_facts(text: str, repo: ParkingRepository) -> tuple[list[str], dict]:
    if not _AVAIL.search(text) and not re.search(r"\bhow many\b.*\b(now|today|currently)\b", text, re.I):
        return [], {}
    now, today = repo.clock.now(), repo.clock.today()
    day = parse_date(text, today)
    facts, values = [], {}

    if _DAY_PASS.search(text):
        d = day or today
        left = repo.day_passes_left(d)
        values["day_passes_left"] = left
        facts.append(f"Day passes still available for {d:%A %d %B %Y}: {left}"
                     + (" (sold out)." if left == 0 else "."))
        return facts, values

    if _CHARGER.search(text):
        d = day or today
        rng, t = parse_time_range(text), parse_time(text)
        if rng:
            start, end = datetime.combine(d, rng[0]), datetime.combine(d, rng[1])
        elif t:
            durs = [x.minutes for x in find_durations(text)]
            start = datetime.combine(d, t)
            end = start + timedelta(minutes=min(durs[0], 60) if durs else 30)
        elif day and day != today:
            start, end = datetime.combine(d, datetime.min.time()), None
        else:
            start, end = now, now + timedelta(minutes=1)
        if end is None:  # whole day asked: show the first free slots
            slots = repo.next_free_slots(start.replace(hour=6), 30, limit=5, horizon_hours=18)
            values["free_slots"] = [s.strftime("%H:%M") for s in slots]
            facts.append(f"First free 30-minute charging start times on {d:%A %d %B}: "
                         + (", ".join(values["free_slots"]) or "none"))
            return facts, values
        free = repo.free_chargers(start, end)
        values["free_chargers"] = free
        when = "right now" if end - start == timedelta(minutes=1) else f"on {d:%A %d %B} from {start:%H:%M} to {end:%H:%M}"
        facts.append(f"Free chargers {when}: {free} of {repo.capacity()['chargers']}.")
        if free == 0:
            alt = repo.next_free_slots(start, int((end - start).total_seconds() // 60) or 30)
            if alt:
                facts.append("Nearest free start times: " + ", ".join(a.strftime("%a %d %b %H:%M") for a in alt) + ".")
        return facts, values

    a = repo.availability_now()
    values.update(free_total=a.free_total, free_for_walk_in=a.free_for_walk_in,
                  free_standard=a.free_by_type.get("standard", 0))
    facts.append(
        f"Live availability right now: {a.free_total} parking spaces are free "
        f"({a.free_by_type.get('standard', 0)} standard, {a.free_by_type.get('disabled', 0)} accessible, "
        f"{a.free_by_type.get('long', 0)} long-vehicle). "
        f"{a.free_for_walk_in} standard spaces are open to hourly visitors without a booking; "
        f"the rest are held for subscribers and booked day passes."
        + ("" if a.walk_in_open else " The car park is currently closed to walk-in hourly visitors.")
    )
    return facts, values


def quote_from_text(text: str, repo: ParkingRepository) -> Quote | None:
    low = text.lower()
    durations = find_durations(text)
    day_pass = bool(_DAY_PASS.search(text))
    if not durations:
        return None
    compare = day_pass and bool(re.search(r"cheaper|better|worth|\bor\b|compare|should i", low))
    has_day_pass = day_pass and bool(re.search(r"\b(have|had|got|with|bought|booked|using)\b[^.?!]*day[- ]?pass", low))

    def first(role: str) -> float | None:
        return next((d.minutes for d in durations if d.role == role), None)

    charging = first("charging") or 0
    overstay = first("overstay") or 0
    parking = first("parking")
    total = first("total")
    if parking is None and total is None:
        total = first("unknown")
    if not any((charging, overstay, parking, total)):
        return None
    if parking is not None and not charging:
        total, parking = parking, None  # plain "X hours of parking" is the whole stay

    return build_quote(
        total_min=total, parking_min=parking, charging_min=charging, overstay_min=overstay,
        valet="valet" in low, is_subscriber=mentions_subscriber(text),
        day_pass=has_day_pass and not compare, compare=compare, rates=repo.rates(),
    )


def build_facts(text: str, repo: ParkingRepository) -> FactResult:
    facts, values = core_facts(repo)
    avail_facts, avail_values = availability_facts(text, repo)
    quote = quote_from_text(text, repo)
    result = FactResult(facts=avail_facts + facts, quote=quote, values={**values, **avail_values})
    if quote:
        result.facts.insert(0, quote.as_fact())
        result.values["quote_total"] = quote.total
        result.values["quote_text"] = quote.as_text()
        if quote.recommendation:
            result.values["recommendation"] = "day_pass" if "day pass is cheaper" in quote.recommendation else "hourly"
    return result
