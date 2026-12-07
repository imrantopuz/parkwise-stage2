"""Pure pricing functions. All rates come from the database (tariff + business_rules),
so changing a price is a data change, not a code change."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TariffRow:
    from_hour: int
    to_hour: int | None
    price_per_hour: float


@dataclass(frozen=True)
class Rates:
    tariff: tuple[TariffRow, ...]
    day_pass_price: float = 45.0
    day_pass_hours: int = 24
    charge_block_min: int = 30
    charge_max_blocks: int = 2
    charge_price_per_block: float = 10.0
    subscriber_charge_discount: float = 0.5
    valet_fee: float = 10.0
    overstay_block_min: int = 30
    overstay_penalty_per_block: float = 20.0

    @classmethod
    def from_db(cls, tariff_rows: list[tuple[int, int | None, float]], rules: dict[str, str]) -> Rates:
        def num(key: str, default: float) -> float:
            return float(rules.get(key, default))

        return cls(
            tariff=tuple(TariffRow(*r) for r in sorted(tariff_rows)),
            day_pass_price=num("day_pass_price", 45),
            day_pass_hours=int(num("day_pass_hours", 24)),
            charge_block_min=int(num("charge_block_min", 30)),
            charge_max_blocks=int(num("charge_max_blocks", 2)),
            charge_price_per_block=num("charge_price_per_block", 10),
            subscriber_charge_discount=num("subscriber_charge_discount", 0.5),
            valet_fee=num("valet_fee", 10),
            overstay_block_min=int(num("overstay_block_min", 30)),
            overstay_penalty_per_block=num("overstay_penalty_per_block", 20),
        )


DEFAULT_RATES = Rates(tariff=(TariffRow(1, 1, 5.0), TariffRow(2, 2, 4.0), TariffRow(3, None, 3.0)))


def billed_hours(minutes: float) -> int:
    """Every started hour counts as a full hour, with no grace period."""
    return math.ceil(minutes / 60) if minutes > 0 else 0


def hour_rate(n: int, rates: Rates) -> float:
    for row in rates.tariff:
        if n >= row.from_hour and (row.to_hour is None or n <= row.to_hour):
            return row.price_per_hour
    raise ValueError(f"No tariff row for hour {n}")


def parking_price(minutes: float, rates: Rates = DEFAULT_RATES) -> float:
    """Total hourly price for a non-subscriber stay."""
    return float(sum(hour_rate(n, rates) for n in range(1, billed_hours(minutes) + 1)))


def charging_blocks(minutes: float, rates: Rates = DEFAULT_RATES) -> int:
    return math.ceil(minutes / rates.charge_block_min) if minutes > 0 else 0


def charging_price(blocks: int, is_subscriber: bool, rates: Rates = DEFAULT_RATES) -> float:
    factor = rates.subscriber_charge_discount if is_subscriber else 1.0
    return blocks * rates.charge_price_per_block * factor


def overstay_penalty(minutes: float, rates: Rates = DEFAULT_RATES) -> float:
    """Penalty per started overstay block; it replaces the parking fee for that time."""
    blocks = math.ceil(minutes / rates.overstay_block_min) if minutes > 0 else 0
    return blocks * rates.overstay_penalty_per_block


def day_pass_total(stay_minutes: float, rates: Rates = DEFAULT_RATES) -> float:
    """Day pass covers the first 24 h from entry; after that the hourly tariff restarts at hour 1."""
    extra = max(0.0, stay_minutes - rates.day_pass_hours * 60)
    return rates.day_pass_price + parking_price(extra, rates)


@dataclass
class Quote:
    items: list[tuple[str, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    recommendation: str | None = None

    @property
    def total(self) -> float:
        return float(sum(a for _, a in self.items))

    def as_dict(self) -> dict:
        return {"items": self.items, "total": self.total, "notes": self.notes, "recommendation": self.recommendation}

    def as_text(self) -> str:
        """Plain-language quote used when the LLM answer must be replaced (price check) or the LLM is down."""
        if self.recommendation:
            return " ".join([self.recommendation, *self.notes[:1]])
        parts = " + ".join(f"{label} {fmt_usd(a)}" for label, a in self.items)
        text = f"The total is {fmt_usd(self.total)}" + (f" ({parts})." if parts else ".")
        return " ".join([text, *self.notes])

    def as_fact(self) -> str:
        parts = "; ".join(f"{label}: {fmt_usd(a)}" for label, a in self.items)
        text = f"QUOTE (computed by the billing system, use these exact numbers): {parts}. TOTAL = {fmt_usd(self.total)}."
        if self.recommendation:
            text += f" RECOMMENDATION: {self.recommendation}"
        if self.notes:
            text += " NOTES: " + " ".join(self.notes)
        return text


def fmt_usd(amount: float) -> str:
    return f"{amount:g} USD"


def fmt_duration(minutes: float) -> str:
    h, m = divmod(int(round(minutes)), 60)
    if h and m:
        return f"{h} h {m} min"
    return f"{h} h" if h else f"{m} min"


def build_quote(
    *,
    total_min: float | None = None,
    parking_min: float | None = None,
    charging_min: float = 0,
    overstay_min: float = 0,
    valet: bool = False,
    is_subscriber: bool | None = None,
    day_pass: bool = False,
    compare: bool = False,
    rates: Rates = DEFAULT_RATES,
) -> Quote:
    """Price a described stay. `total_min` includes charging time; `parking_min` excludes it."""
    q = Quote()
    sub = bool(is_subscriber)

    if compare:
        stay = total_min if total_min is not None else (parking_min or 0)
        hourly, dp = parking_price(stay, rates), day_pass_total(stay, rates)
        q.items.append((f"Hourly parking for {fmt_duration(stay)} ({billed_hours(stay)} billed hours)", hourly))
        q.notes.append(f"A day pass for the same stay costs {fmt_usd(dp)}.")
        q.recommendation = (
            f"The day pass is cheaper ({fmt_usd(dp)} vs {fmt_usd(hourly)} hourly)." if dp < hourly
            else f"Hourly parking is cheaper ({fmt_usd(hourly)} vs {fmt_usd(dp)} for a day pass)." if hourly < dp
            else f"Both cost the same ({fmt_usd(hourly)})."
        )
        q.items = [("Cheapest option", min(hourly, dp))]
        q.notes.insert(0, f"Hourly parking for {fmt_duration(stay)} ({billed_hours(stay)} billed hours) costs {fmt_usd(hourly)}.")
        return q

    if charging_min:
        blocks = charging_blocks(charging_min, rates)
        if blocks > rates.charge_max_blocks:
            q.notes.append(
                f"A charging booking is limited to {rates.charge_max_blocks * rates.charge_block_min} minutes; "
                f"the quote uses the maximum."
            )
            blocks = rates.charge_max_blocks
        label = f"Charging {blocks} x {rates.charge_block_min} min" + (" (subscriber half price)" if sub else "")
        q.items.append((label, charging_price(blocks, sub, rates)))
        q.notes.append("Time on the charger is not billed as parking.")
    if valet:
        q.items.append(("Valet after charging", rates.valet_fee))
    if overstay_min:
        q.items.append((f"Overstay penalty for {fmt_duration(overstay_min)} on the charger", overstay_penalty(overstay_min, rates)))
        q.notes.append("The overstay penalty replaces the parking fee for that time.")

    if parking_min is None and total_min is not None:
        parking_min = max(0.0, total_min - charging_min - overstay_min)
    parking_min = parking_min or 0

    if day_pass:
        stay = parking_min
        q.items.append(("Day pass (first 24 h)", rates.day_pass_price))
        extra = max(0.0, stay - rates.day_pass_hours * 60)
        if extra:
            q.items.append((f"Hourly parking after 24 h ({fmt_duration(extra)}, {billed_hours(extra)} billed hours)",
                            parking_price(extra, rates)))
    elif parking_min:
        if sub:
            q.notes.append("Parking is included in the monthly subscription, so no parking fee applies.")
        else:
            q.items.append((f"Parking {fmt_duration(parking_min)} ({billed_hours(parking_min)} billed hours)",
                            parking_price(parking_min, rates)))
    return q
