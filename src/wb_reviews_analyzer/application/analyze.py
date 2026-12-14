"""Summarize review groups and compare an older period with a newer one."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

from wb_reviews_analyzer.application.collect import CollectReviews
from wb_reviews_analyzer.application.errors import LlmNotConfiguredError
from wb_reviews_analyzer.application.json_text import extract_json_object, string_list
from wb_reviews_analyzer.application.ports import (
    AnalysisRepository,
    ChatMessage,
    TextGenerator,
)
from wb_reviews_analyzer.domain.entities import Review, average_rating
from wb_reviews_analyzer.domain.value_objects import DateRange, ProductId

UTC = timezone.utc
PROCESSOR_NAME = "reviews.full_analysis"
BATCH_SIZE = 40
MAX_ANALYZED = 200
MAX_TEXT = 800


@dataclass
class IssueNote:
    issue: str
    frequency: str
    examples: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "issue": self.issue,
            "frequency": self.frequency,
            "examples": self.examples,
        }


@dataclass
class GroupSummary:
    label: str
    period_from: str | None
    period_to: str | None
    total_reviews: int
    analyzed_reviews: int
    average_rating: float | None
    pros: list[str]
    cons: list[str]
    common_issues: list[IssueNote]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "period": {"from": self.period_from, "to": self.period_to},
            "totalReviews": self.total_reviews,
            "analyzedReviews": self.analyzed_reviews,
            "averageRating": self.average_rating,
            "pros": self.pros,
            "cons": self.cons,
            "commonIssues": [issue.to_dict() for issue in self.common_issues],
            "summary": self.summary,
        }


@dataclass
class PeriodComparison:
    new_issues: list[str]
    resolved_issues: list[str]
    increased_issues: list[str]
    decreased_issues: list[str]
    positive_changes: list[str]
    overall_changes: str

    def to_dict(self) -> dict[str, object]:
        return {
            "newIssues": self.new_issues,
            "resolvedIssues": self.resolved_issues,
            "increasedIssues": self.increased_issues,
            "decreasedIssues": self.decreased_issues,
            "positiveChanges": self.positive_changes,
            "overallChanges": self.overall_changes,
        }


@dataclass
class AnalysisReport:
    product_id: str
    collection_period: dict[str, str | None]
    split_period: dict[str, object]
    total_count: int
    statistics: dict[str, int]
    rating_change: dict[str, float | None]
    old_reviews: GroupSummary
    new_reviews: GroupSummary
    differences: PeriodComparison
    source_limited: bool
    model: str

    def to_dict(self) -> dict[str, object]:
        return {
            "productId": self.product_id,
            "collectionPeriod": self.collection_period,
            "splitPeriod": self.split_period,
            "totalInCollection": self.total_count,
            "statistics": self.statistics,
            "ratingChange": self.rating_change,
            "oldReviews": self.old_reviews.to_dict(),
            "newReviews": self.new_reviews.to_dict(),
            "differences": self.differences.to_dict(),
            "sourceLimited": self.source_limited,
            "metadata": {"model": self.model},
        }


class AnalyzeReviews:
    def __init__(
        self,
        collector: CollectReviews,
        analysis_repository: AnalysisRepository,
        generator: TextGenerator,
        *,
        model_name: str,
    ) -> None:
        self._collector = collector
        self._analysis_repository = analysis_repository
        self._generator = generator
        self._model_name = model_name

    async def execute(
        self,
        product_id: ProductId,
        *,
        refresh: bool,
        collection_period: DateRange | None,
        split_days: int,
        now: datetime | None = None,
    ) -> tuple[AnalysisReport, bool]:
        moment = now or datetime.now(UTC)
        collected = await self._collector.execute(product_id, refresh=refresh)
        scoped, new_period = collected.for_request(
            collection_period=collection_period,
            split_days=split_days,
            now=moment,
        )
        split = scoped.split(new_period)
        report_period = _collection_bounds(scoped, collection_period)
        input_hash = _input_hash(
            product_id,
            collection_period,
            split_days,
            scoped.reviews,
        )

        if not refresh:
            cached = self._analysis_repository.find(
                product_id,
                PROCESSOR_NAME,
                self._model_name,
                input_hash,
            )
            if cached is not None:
                return _report_from_dict(cached, self._model_name), True

        if not self._generator.configured():
            raise LlmNotConfiguredError(self._model_name)

        old_summary = await self._summarize(split.old_reviews, "старые")
        new_summary = await self._summarize(split.new_reviews, "новые")
        differences = await self._compare(old_summary, new_summary)
        old_rating = average_rating(split.old_reviews)
        new_rating = average_rating(split.new_reviews)
        report = AnalysisReport(
            product_id=str(product_id),
            collection_period=report_period,
            split_period={
                "days": split_days,
                "from": _iso(new_period.start),
                "to": _iso(new_period.end),
            },
            total_count=scoped.total_count,
            statistics={"newCount": split.new_count, "oldCount": split.old_count},
            rating_change={
                "old": old_rating,
                "new": new_rating,
                "difference": _rating_delta(old_rating, new_rating),
            },
            old_reviews=old_summary,
            new_reviews=new_summary,
            differences=differences,
            source_limited=collected.source_limited,
            model=self._model_name,
        )
        self._analysis_repository.save(
            product_id,
            PROCESSOR_NAME,
            self._model_name,
            input_hash,
            report.to_dict(),
        )
        return report, False

    async def _summarize(self, reviews: tuple[Review, ...], label: str) -> GroupSummary:
        commented = [review for review in reviews if review.has_comment()]
        chosen = _even_sample(commented, MAX_ANALYZED)
        period_from, period_to = _review_bounds(reviews)
        if not chosen:
            return GroupSummary(
                label=label,
                period_from=period_from,
                period_to=period_to,
                total_reviews=len(reviews),
                analyzed_reviews=0,
                average_rating=average_rating(reviews),
                pros=[],
                cons=[],
                common_issues=[],
                summary="Нет отзывов с текстом за этот период.",
            )

        batches = [chosen[index : index + BATCH_SIZE] for index in range(0, len(chosen), BATCH_SIZE)]
        partials: list[dict[str, object]] = []
        for index, batch in enumerate(batches):
            partials.append(await self._summarize_batch(batch, f"{label}, часть {index + 1}"))
            if index < len(batches) - 1:
                await asyncio.sleep(0.5)
        merged = partials[0] if len(partials) == 1 else await self._merge_partials(partials, label)
        return GroupSummary(
            label=label,
            period_from=period_from,
            period_to=period_to,
            total_reviews=len(reviews),
            analyzed_reviews=len(chosen),
            average_rating=average_rating(reviews),
            pros=string_list(merged.get("pros")),
            cons=string_list(merged.get("cons")),
            common_issues=_issues(merged.get("common_issues")),
            summary=_text(merged.get("summary")) or f"Проанализировано отзывов: {len(chosen)}.",
        )

    async def _summarize_batch(self, reviews: Sequence[Review], label: str) -> dict[str, object]:
        lines = []
        for index, review in enumerate(reviews, start=1):
            rating = review.rating if review.rating is not None else "?"
            body = review.narrative().replace("\n", " ")[:MAX_TEXT]
            lines.append(f"{index}. [{rating}/5] {body}")
        system = (
            "Ты анализируешь отзывы покупателей. Отвечай только валидным JSON без текста вокруг. "
            "Пиши на русском. В каждом списке не больше 5 пунктов. Формат:\n"
            '{"pros":["плюс"],"cons":["минус"],'
            '"common_issues":[{"issue":"проблема","frequency":"часто|средне|редко","examples":["цитата"]}],'
            '"summary":"1-2 предложения об общей тональности"}'
        )
        user = (
            f"Проанализируй группу «{label}» ({len(reviews)} отзывов):\n\n"
            + "\n".join(lines)
        )
        raw = await self._generator.complete(
            [ChatMessage("system", system), ChatMessage("user", user)],
            temperature=0.1,
            max_tokens=1200,
        )
        return extract_json_object(raw) or {}

    async def _merge_partials(self, partials: list[dict[str, object]], label: str) -> dict[str, object]:
        compact = []
        for index, partial in enumerate(partials, start=1):
            compact.append(
                f"Часть {index}: плюсы {partial.get('pros')}; минусы {partial.get('cons')}; "
                f"сводка {partial.get('summary')}"
            )
        system = (
            "Объедини частичные сводки в один JSON того же формата. "
            "Не выдумывай факты, которых нет в частях. Пиши на русском. Только JSON."
        )
        raw = await self._generator.complete(
            [
                ChatMessage("system", system),
                ChatMessage("user", f"Группа «{label}»:\n" + "\n".join(compact)),
            ],
            temperature=0.1,
            max_tokens=1200,
        )
        parsed = extract_json_object(raw)
        if parsed:
            return parsed
        pros: list[str] = []
        cons: list[str] = []
        issues: list[object] = []
        summaries: list[str] = []
        for partial in partials:
            pros.extend(string_list(partial.get("pros"), limit=20))
            cons.extend(string_list(partial.get("cons"), limit=20))
            found = partial.get("common_issues")
            if isinstance(found, list):
                issues.extend(found)
            text = _text(partial.get("summary"))
            if text:
                summaries.append(text)
        return {
            "pros": _unique(pros)[:5],
            "cons": _unique(cons)[:5],
            "common_issues": issues[:5],
            "summary": " ".join(summaries),
        }

    async def _compare(self, old: GroupSummary, new: GroupSummary) -> PeriodComparison:
        if old.analyzed_reviews == 0 and new.analyzed_reviews == 0:
            return PeriodComparison([], [], [], [], [], "В обеих группах нет текстовых отзывов.")
        payload = (
            f"СТАРЫЕ ({old.total_reviews} отзывов, оценка {old.average_rating}):\n"
            f"Плюсы: {_join(old.pros)}\nМинусы: {_join(old.cons)}\n"
            f"Проблемы: {_join(issue.issue for issue in old.common_issues)}\n"
            f"Сводка: {old.summary}\n\n"
            f"НОВЫЕ ({new.total_reviews} отзывов, оценка {new.average_rating}):\n"
            f"Плюсы: {_join(new.pros)}\nМинусы: {_join(new.cons)}\n"
            f"Проблемы: {_join(issue.issue for issue in new.common_issues)}\n"
            f"Сводка: {new.summary}\n"
        )
        system = (
            "Сравни старые и новые отзывы и ответь только JSON на русском:\n"
            '{"new_issues":[],"resolved_issues":[],"increased_issues":[],'
            '"decreased_issues":[],"positive_changes":[],"overall_changes":"1-2 предложения"}'
        )
        raw = await self._generator.complete(
            [ChatMessage("system", system), ChatMessage("user", payload)],
            temperature=0.1,
            max_tokens=800,
        )
        parsed = extract_json_object(raw) or {}
        return PeriodComparison(
            new_issues=string_list(parsed.get("new_issues")),
            resolved_issues=string_list(parsed.get("resolved_issues")),
            increased_issues=string_list(parsed.get("increased_issues")),
            decreased_issues=string_list(parsed.get("decreased_issues")),
            positive_changes=string_list(parsed.get("positive_changes")),
            overall_changes=_text(parsed.get("overall_changes"))
            or "Сравнение выполнено без текстового вывода модели.",
        )


def _issues(value: object) -> list[IssueNote]:
    if not isinstance(value, list):
        return []
    notes: list[IssueNote] = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        issue = _text(entry.get("issue"))
        if not issue:
            continue
        frequency = _text(entry.get("frequency")) or "не указано"
        notes.append(IssueNote(issue, frequency, string_list(entry.get("examples"), limit=3)))
        if len(notes) >= 5:
            break
    return notes


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _join(items: Sequence[str]) -> str:
    cleaned = [item for item in items if item]
    return ", ".join(cleaned) if cleaned else "нет"


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _even_sample(reviews: Sequence[Review], limit: int) -> list[Review]:
    if len(reviews) <= limit:
        return list(reviews)
    if limit <= 1:
        return [reviews[0]]
    step = (len(reviews) - 1) / (limit - 1)
    return [reviews[round(index * step)] for index in range(limit)]


def _iso(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    aware = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _review_bounds(reviews: Sequence[Review]) -> tuple[str | None, str | None]:
    dated = sorted(review.created_at for review in reviews if review.created_at is not None)
    if not dated:
        return None, None
    return _iso(dated[0]), _iso(dated[-1])


def _collection_bounds(
    collection_reviews: object,
    requested: DateRange | None,
) -> dict[str, str | None]:
    if requested is not None:
        return {"from": _iso(requested.start), "to": _iso(requested.end)}
    bounds = collection_reviews.bounds() if hasattr(collection_reviews, "bounds") else None
    if bounds is None:
        return {"from": None, "to": None}
    return {"from": _iso(bounds[0]), "to": _iso(bounds[1])}


def _rating_delta(old: float | None, new: float | None) -> float | None:
    if old is None or new is None:
        return None
    return round(new - old, 1)


def _input_hash(
    product_id: ProductId,
    period: DateRange | None,
    split_days: int,
    reviews: tuple[Review, ...],
) -> str:
    period_key = "all" if period is None else f"{_iso(period.start)}|{_iso(period.end)}"
    identities = ",".join(sorted(review.external_id for review in reviews))
    raw = f"{product_id}|{period_key}|{split_days}|{identities}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _report_from_dict(payload: dict[str, object], model_name: str) -> AnalysisReport:
    old_raw = payload.get("oldReviews") if isinstance(payload.get("oldReviews"), dict) else {}
    new_raw = payload.get("newReviews") if isinstance(payload.get("newReviews"), dict) else {}
    diff_raw = payload.get("differences") if isinstance(payload.get("differences"), dict) else {}
    stats = payload.get("statistics") if isinstance(payload.get("statistics"), dict) else {}
    rating = payload.get("ratingChange") if isinstance(payload.get("ratingChange"), dict) else {}
    collection = (
        payload.get("collectionPeriod") if isinstance(payload.get("collectionPeriod"), dict) else {}
    )
    split = payload.get("splitPeriod") if isinstance(payload.get("splitPeriod"), dict) else {}
    return AnalysisReport(
        product_id=str(payload.get("productId", "")),
        collection_period={
            "from": _optional_str(collection.get("from")),
            "to": _optional_str(collection.get("to")),
        },
        split_period=dict(split),
        total_count=int(payload.get("totalInCollection") or 0),
        statistics={
            "newCount": int(stats.get("newCount") or 0),
            "oldCount": int(stats.get("oldCount") or 0),
        },
        rating_change={
            "old": _optional_float(rating.get("old")),
            "new": _optional_float(rating.get("new")),
            "difference": _optional_float(rating.get("difference")),
        },
        old_reviews=_summary_from_dict(old_raw, "старые"),
        new_reviews=_summary_from_dict(new_raw, "новые"),
        differences=PeriodComparison(
            new_issues=string_list(diff_raw.get("newIssues"), limit=20),
            resolved_issues=string_list(diff_raw.get("resolvedIssues"), limit=20),
            increased_issues=string_list(diff_raw.get("increasedIssues"), limit=20),
            decreased_issues=string_list(diff_raw.get("decreasedIssues"), limit=20),
            positive_changes=string_list(diff_raw.get("positiveChanges"), limit=20),
            overall_changes=_text(diff_raw.get("overallChanges")),
        ),
        source_limited=bool(payload.get("sourceLimited")),
        model=model_name,
    )


def _summary_from_dict(payload: dict[str, object], label: str) -> GroupSummary:
    period = payload.get("period") if isinstance(payload.get("period"), dict) else {}
    return GroupSummary(
        label=label,
        period_from=_optional_str(period.get("from")),
        period_to=_optional_str(period.get("to")),
        total_reviews=int(payload.get("totalReviews") or 0),
        analyzed_reviews=int(payload.get("analyzedReviews") or 0),
        average_rating=_optional_float(payload.get("averageRating")),
        pros=string_list(payload.get("pros"), limit=20),
        cons=string_list(payload.get("cons"), limit=20),
        common_issues=_issues(payload.get("commonIssues")),
        summary=_text(payload.get("summary")),
    )


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _optional_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None
