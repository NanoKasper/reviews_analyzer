"""Value objects that protect domain invariants."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from wb_reviews_analyzer.domain.errors import InvalidDateRangeError, InvalidProductIdError

UTC = timezone.utc


@dataclass(frozen=True)
class ProductId:
    """Numeric marketplace identifier. Wildberries accepts both imtId and nmId."""

    value: str

    @classmethod
    def parse(cls, raw: object) -> ProductId:
        text = "" if raw is None else str(raw).strip()
        if not text.isdigit() or not 1 <= len(text) <= 20:
            raise InvalidProductIdError(text or "empty")
        return cls(text)

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class DateRange:
    """Inclusive UTC interval."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise InvalidDateRangeError("Date range bounds must be timezone-aware")
        if self.start > self.end:
            raise InvalidDateRangeError("Date range start must not be after the end")

    def contains(self, moment: datetime) -> bool:
        aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
        return self.start <= aware.astimezone(UTC) <= self.end

    @classmethod
    def last_days(cls, days: int, *, now: datetime) -> DateRange:
        if days < 1:
            raise InvalidDateRangeError("The number of days must be at least 1")
        end_clock = now.astimezone(UTC)
        end = end_clock.replace(hour=23, minute=59, second=59, microsecond=999000)
        start_day = (end - timedelta(days=days)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return cls(start_day, end)

    @classmethod
    def from_calendar_dates(cls, start: date, end: date) -> DateRange:
        start_at = datetime(start.year, start.month, start.day, tzinfo=UTC)
        end_at = datetime(
            end.year, end.month, end.day, 23, 59, 59, 999000, tzinfo=UTC
        )
        return cls(start_at, end_at)
