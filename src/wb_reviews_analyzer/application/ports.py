"""Ports. Use cases depend on these protocols, not on HTTP or SQLAlchemy."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence

from wb_reviews_analyzer.domain.entities import Review
from wb_reviews_analyzer.domain.value_objects import ProductId


@dataclass(frozen=True)
class CatalogSnapshot:
    feedback_count: int | None
    valuation: str | None


@dataclass(frozen=True)
class ReviewPage:
    reviews: tuple[Review, ...]
    catalog: CatalogSnapshot


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class ReviewSource(Protocol):
    async def fetch_page(self, product_id: ProductId, skip: int, take: int) -> ReviewPage:
        """Return one page. An empty page means there is nothing further."""


class ReviewRepository(Protocol):
    def list_for_product(self, product_id: ProductId) -> list[Review]:
        """Reviews already stored for this product, newest first."""

    def upsert(
        self,
        product_id: ProductId,
        reviews: Sequence[Review],
        catalog: CatalogSnapshot | None,
    ) -> int:
        """Insert reviews that are not already stored. Return how many were added."""

    def last_collected_at(self, product_id: ProductId) -> datetime | None:
        """When this product's reviews were last written."""


class AnalysisRepository(Protocol):
    def find(
        self,
        product_id: ProductId,
        processor_name: str,
        processor_version: str,
        input_hash: str,
    ) -> dict[str, object] | None:
        """Return a completed analysis payload, if one was stored for this input."""

    def save(
        self,
        product_id: ProductId,
        processor_name: str,
        processor_version: str,
        input_hash: str,
        result: dict[str, object],
    ) -> None:
        """Store a completed analysis."""


class TextGenerator(Protocol):
    def configured(self) -> bool:
        """Whether this provider has the settings required to answer."""

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Return the model text. Raise LlmError when the provider fails."""
