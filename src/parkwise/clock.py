"""A tiny clock abstraction so tests, demos and evaluation can freeze 'now'."""
from __future__ import annotations

from datetime import date, datetime


class Clock:
    def __init__(self, fixed: datetime | None = None):
        self.fixed = fixed.replace(second=0, microsecond=0) if fixed else None

    def now(self) -> datetime:
        return self.fixed or datetime.now().replace(second=0, microsecond=0)

    def today(self) -> date:
        return self.now().date()
