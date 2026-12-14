"""Load reviews from storage, or from Wildberries when storage is empty or stale."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone

from wb_reviews_analyzer.application.ports import (
    CatalogSnapshot,
    ReviewRepository,
    ReviewSource,
)
from wb_reviews_analyzer.domain.entities import Review, ReviewCollection
from wb_reviews_analyzer.domain.value_objects import DateRange, ProductId

UTC = timezone.utc


@dataclass(frozen=True)
class CollectedReviews:
    collection: ReviewCollection
    from_cache: bool
    source_limited: bool
    catalog: CatalogSnapshot | None
    added_count: int

    def for_request(
        self,
        *,
        collection_period: DateRange | None,
        split_days: int,
        now: datetime,
    ) -> tuple[ReviewCollection, DateRange]:
        scoped = (
            self.collection
            if collection_period is None
            else self.collection.filter_by_period(collection_period)
        )
        new_period = DateRange.last_days(split_days, now=now)
        return scoped, new_period


class CollectReviews:
    def __init__(
        self,
        source: ReviewSource,
        repository: ReviewRepository,
        *,
        page_size: int = 100,
        max_pages: int = 50,
        pause_seconds: float = 0.2,
    ) -> None:
        self._source = source
        self._repository = repository
        self._page_size = page_size
        self._max_pages = max_pages
        self._pause_seconds = pause_seconds

    async def execute(self, product_id: ProductId, *, refresh: bool) -> CollectedReviews:
        stored = self._repository.list_for_product(product_id)
        if stored and not refresh:
            return CollectedReviews(
                collection=ReviewCollection(product_id, tuple(stored)),
                from_cache=True,
                source_limited=False,
                catalog=None,
                added_count=0,
            )

        known_ids = {review.external_id for review in stored}
        fetched, limited, catalog = await self._fetch(
            product_id,
            known_ids=known_ids,
            newest_stored=_newest(stored),
        )
        added = self._repository.upsert(product_id, fetched, catalog)
        reviews = self._repository.list_for_product(product_id)
        return CollectedReviews(
            collection=ReviewCollection(product_id, tuple(reviews)),
            from_cache=False,
            source_limited=limited,
            catalog=catalog,
            added_count=added,
        )

    async def _fetch(
        self,
        product_id: ProductId,
        *,
        known_ids: set[str],
        newest_stored: datetime | None,
    ) -> tuple[list[Review], bool, CatalogSnapshot | None]:
        collected: list[Review] = []
        seen_ids: set[str] = set()
        signatures: set[tuple[str, ...]] = set()
        catalog: CatalogSnapshot | None = None
        limited = False
        skip = 0

        for page_index in range(self._max_pages):
            page = await self._source.fetch_page(product_id, skip, self._page_size)
            catalog = page.catalog
            if not page.reviews:
                break

            signature = tuple(review.external_id for review in page.reviews)
            if signature in signatures:
                # The public feed currently repeats the same window for every skip.
                limited = True
                break
            signatures.add(signature)

            hit_known = False
            for review in page.reviews:
                if review.external_id in known_ids:
                    hit_known = True
                    continue
                if review.external_id in seen_ids:
                    continue
                seen_ids.add(review.external_id)
                collected.append(review)

            if hit_known and _page_reached_stored_history(page.reviews, newest_stored):
                break

            if len(page.reviews) < self._page_size:
                announced = catalog.feedback_count if catalog else None
                if announced is not None and announced > len(seen_ids) + len(known_ids):
                    limited = True
                break

            skip += len(page.reviews)
            if page_index < self._max_pages - 1 and self._pause_seconds:
                await asyncio.sleep(self._pause_seconds)

        return collected, limited, catalog


def _newest(reviews: list[Review]) -> datetime | None:
    dated = [review.created_at for review in reviews if review.created_at is not None]
    if not dated:
        return None
    return max(dated)


def _page_reached_stored_history(
    reviews: tuple[Review, ...],
    newest_stored: datetime | None,
) -> bool:
    """Stop paging once this page overlaps reviews we already keep.

    Date-descending feeds put unseen reviews on the first pages. When the
    oldest review on the page is at least as old as the newest stored review,
    later pages are history we already have. Undated pages stop as well,
    because there is no order to trust.
    """
    if newest_stored is None:
        return True
    dated = [review.created_at for review in reviews if review.created_at is not None]
    if not dated:
        return True
    oldest_on_page = min(dated)
    if oldest_on_page.tzinfo is None:
        oldest_on_page = oldest_on_page.replace(tzinfo=UTC)
    stored = newest_stored if newest_stored.tzinfo else newest_stored.replace(tzinfo=UTC)
    return oldest_on_page.astimezone(UTC) <= stored.astimezone(UTC)
