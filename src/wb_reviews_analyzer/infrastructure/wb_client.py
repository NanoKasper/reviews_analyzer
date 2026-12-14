"""HTTP client for the public Wildberries feedback feed."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any, Mapping

import httpx

from wb_reviews_analyzer.application.errors import (
    InvalidSourcePayloadError,
    ProductNotFoundError,
    RateLimitError,
    SourceUnavailableError,
)
from wb_reviews_analyzer.application.ports import CatalogSnapshot, ReviewPage
from wb_reviews_analyzer.domain.entities import Review
from wb_reviews_analyzer.domain.value_objects import ProductId

logger = logging.getLogger(__name__)
UTC = timezone.utc

_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "WB-Reviews-Analyzer/0.1",
    "Origin": "https://www.wildberries.ru",
    "Referer": "https://www.wildberries.ru/",
}


class WbFeedbackClient:
    """Reads `GET /feedbacks/v2/{productId}`.

    Checked against feedbacks2.wb.ru on 2026-12-14: the host answers HTTP 200
    and returns `feedbacks` plus `feedbackCount`, but it ignores `skip` and
    `take` and repeats one window. Callers still pass those parameters so a
    host that pages normally keeps working. `feedbacks1.wb.ru` did not connect
    from this network.
    """

    def __init__(
        self,
        base_urls: list[str],
        *,
        timeout_seconds: float = 15,
        client: httpx.AsyncClient | None = None,
        max_attempts: int = 2,
    ) -> None:
        if not base_urls:
            raise ValueError("At least one Wildberries base URL is required")
        self._base_urls = base_urls
        self._timeout = timeout_seconds
        self._client = client
        self._max_attempts = max_attempts

    async def fetch_page(self, product_id: ProductId, skip: int, take: int) -> ReviewPage:
        last_error: Exception | None = None
        for base_url in self._base_urls:
            url = f"{base_url}/feedbacks/v2/{product_id.value}"
            try:
                payload = await self._get_json(product_id, url, skip, take)
            except ProductNotFoundError:
                raise
            except (SourceUnavailableError, RateLimitError, InvalidSourcePayloadError) as exc:
                last_error = exc
                logger.warning("Wildberries host failed: %s", exc)
                continue
            return self._parse(product_id, payload)
        if last_error is not None:
            raise last_error
        raise SourceUnavailableError(str(product_id), "no feedback hosts are configured")

    async def _get_json(
        self,
        product_id: ProductId,
        url: str,
        skip: int,
        take: int,
    ) -> Mapping[str, Any]:
        params = {"skip": skip, "take": take, "sort": "dateDesc"}
        own_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self._timeout, headers=_HEADERS)
        try:
            for attempt in range(1, self._max_attempts + 1):
                try:
                    response = await client.get(url, params=params)
                except httpx.TimeoutException as exc:
                    if attempt < self._max_attempts:
                        continue
                    raise SourceUnavailableError(str(product_id), "timeout") from exc
                except httpx.HTTPError as exc:
                    raise SourceUnavailableError(str(product_id), str(exc)) from exc

                if response.status_code == 404:
                    raise ProductNotFoundError(str(product_id))
                if response.status_code == 429:
                    if attempt < self._max_attempts:
                        continue
                    raise RateLimitError(str(product_id))
                if response.status_code >= 500:
                    if attempt < self._max_attempts:
                        continue
                    raise SourceUnavailableError(
                        str(product_id), f"HTTP {response.status_code}"
                    )
                if response.status_code >= 400:
                    raise SourceUnavailableError(
                        str(product_id), f"HTTP {response.status_code}"
                    )
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise InvalidSourcePayloadError(str(product_id), "response is not JSON") from exc
                if not isinstance(payload, dict):
                    raise InvalidSourcePayloadError(str(product_id), "response is not an object")
                return payload
        finally:
            if own_client:
                await client.aclose()
        raise SourceUnavailableError(str(product_id), "request failed")

    def _parse(self, product_id: ProductId, payload: Mapping[str, Any]) -> ReviewPage:
        feedbacks = payload.get("feedbacks")
        if "feedbacks" not in payload:
            raise InvalidSourcePayloadError(str(product_id), "missing feedbacks")
        if not isinstance(feedbacks, list):
            raise InvalidSourcePayloadError(str(product_id), "feedbacks is not a list")

        reviews: list[Review] = []
        skipped = 0
        for item in feedbacks:
            review = normalize_feedback(str(product_id), item)
            if review is None:
                skipped += 1
                continue
            reviews.append(review)
        if feedbacks and not reviews:
            raise InvalidSourcePayloadError(
                str(product_id), f"none of {len(feedbacks)} feedback objects could be read"
            )
        if skipped:
            logger.info("Skipped %s malformed feedback objects for %s", skipped, product_id)

        count = payload.get("feedbackCount")
        valuation = payload.get("valuation")
        catalog = CatalogSnapshot(
            feedback_count=count if isinstance(count, int) else None,
            valuation=str(valuation) if valuation is not None else None,
        )
        return ReviewPage(tuple(reviews), catalog)


def normalize_feedback(product_id: str, raw: object) -> Review | None:
    if not isinstance(raw, dict):
        return None
    external_id = raw.get("id")
    if not isinstance(external_id, str) or not external_id.strip():
        external_id = _fallback_id(raw)
    rating = _rating(raw.get("productValuation", raw.get("valuation")))
    author = _author(raw.get("wbUserDetails"))
    text = _string(raw.get("text"))
    pros = _string(raw.get("pros"))
    cons = _string(raw.get("cons"))
    color = raw.get("color")
    nm_id = raw.get("nmId")
    return Review(
        external_id=external_id[:128],
        product_id=product_id,
        created_at=_timestamp(raw.get("createdDate")),
        rating=rating,
        author=author[:255] if author else None,
        text=text,
        pros=pros,
        cons=cons,
        color=color if isinstance(color, str) and color else None,
        nm_id=nm_id if isinstance(nm_id, int) else None,
        raw=raw,
    )


def _string(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _rating(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= number <= 5:
        return number
    return None


def _author(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    name = value.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _fallback_id(raw: Mapping[str, Any]) -> str:
    material = "|".join(
        str(raw.get(key, "")) for key in ("createdDate", "text", "pros", "cons", "productValuation")
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]
