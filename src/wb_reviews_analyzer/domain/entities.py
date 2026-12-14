"""Review entity and the collection rules built on top of it."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping, Sequence

from wb_reviews_analyzer.domain.value_objects import DateRange, ProductId


@dataclass(frozen=True)
class Review:
    external_id: str
    product_id: str
    created_at: datetime | None
    rating: int | None
    author: str | None
    text: str
    pros: str
    cons: str
    color: str | None = None
    nm_id: int | None = None
    source: str = "wildberries"
    raw: Mapping[str, object] = field(default_factory=dict, compare=False, hash=False)

    def narrative(self) -> str:
        """Text a buyer actually wrote. Wildberries often stores it in pros or cons."""
        parts = [self.text.strip(), self.pros.strip(), self.cons.strip()]
        return "\n".join(part for part in parts if part)

    def has_comment(self, minimum_length: int = 10) -> bool:
        return len(self.narrative()) > minimum_length


@dataclass(frozen=True)
class PeriodSplit:
    new_period: DateRange
    new_reviews: tuple[Review, ...]
    old_reviews: tuple[Review, ...]

    @property
    def new_count(self) -> int:
        return len(self.new_reviews)

    @property
    def old_count(self) -> int:
        return len(self.old_reviews)


@dataclass(frozen=True)
class ReviewCollection:
    product_id: ProductId
    reviews: tuple[Review, ...]

    @property
    def total_count(self) -> int:
        return len(self.reviews)

    def filter_by_period(self, period: DateRange) -> ReviewCollection:
        selected = tuple(
            review
            for review in self.reviews
            if review.created_at is not None and period.contains(review.created_at)
        )
        return ReviewCollection(self.product_id, selected)

    def split(self, new_period: DateRange) -> PeriodSplit:
        fresh: list[Review] = []
        older: list[Review] = []
        for review in self.reviews:
            if review.created_at is not None and new_period.contains(review.created_at):
                fresh.append(review)
            else:
                older.append(review)
        return PeriodSplit(new_period, tuple(fresh), tuple(older))

    def average_rating(self) -> float | None:
        return average_rating(self.reviews)

    def bounds(self) -> tuple[datetime, datetime] | None:
        dated = sorted(
            review.created_at for review in self.reviews if review.created_at is not None
        )
        if not dated:
            return None
        return dated[0], dated[-1]


def average_rating(reviews: Sequence[Review]) -> float | None:
    ratings = [review.rating for review in reviews if review.rating is not None]
    if not ratings:
        return None
    return round(sum(ratings) / len(ratings), 1)
