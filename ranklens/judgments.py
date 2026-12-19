"""Sensitivity to missing labels in the top-k union of two rankings."""

import math
from collections.abc import Iterator

from .contract import fingerprint, identifier, integer, validate
from .schema import Query, Queue, Report, Study


def influences(before: list[str], after: list[str], grades: dict[str, int]) -> dict[str, float]:
    """Change in trial minus baseline DCG when one pooled document earns grade 1."""
    weights: dict[str, float] = {}
    for sign, ranking in ((-1, before), (1, after)):
        for position, doc in enumerate(ranking, 1):
            if doc not in grades:
                weights[doc] = weights.get(doc, 0.0) + sign / math.log2(position + 1)
    return weights


def bounds(
    weights: dict[str, float], positives: int, k: int, ideal: float, delta: float
) -> list[float]:
    """Exact extrema over all binary completions, in O(k log k) time."""
    ordered = sorted(weights.values())
    lower = upper = delta
    low_sum = high_sum = delta * ideal
    for added, (low, high) in enumerate(zip(ordered, reversed(ordered), strict=True), 1):
        # A new grade 1 always follows the known positive grades in an ideal list.
        if positives + added <= k:
            ideal += 1 / math.log2(positives + added + 1)
        low_sum += low
        high_sum += high
        lower = min(lower, low_sum / ideal)
        upper = max(upper, high_sum / ideal)
    return [max(-1.0, lower), min(1.0, upper)]


def review_queue(report: Report, limit: int = 100) -> Queue:
    """Blind queue ordered by absolute DCG influence scaled by the known ideal."""
    import heapq

    integer(limit, 1, 100_000, "limit")

    def entries() -> Iterator[tuple[float, str, str]]:
        for row in report["rows"]:
            grades = row["grades"]
            ideal = math.fsum(
                (2**g - 1) / math.log2(i + 2)
                for i, g in enumerate(sorted(grades.values(), reverse=True)[: report["k"]])
            )
            for doc, w in influences(row["before"], row["after"], grades).items():
                yield (-abs(w) / ideal, row["id"], doc)

    return {
        "sha256": report["sha256"],
        "items": [
            {"query": qid, "document": doc, "grade": None}
            for _, qid, doc in heapq.nsmallest(limit, entries())
        ],
    }


def apply_reviews(study: Study, reviews: Queue) -> Study:
    """Return a relabeled study. Existing labels can never be overwritten."""
    validate(study)
    if type(reviews) is not dict or reviews.keys() != {"sha256", "items"}:
        raise ValueError("expected a review queue with sha256 and items")
    if reviews["sha256"] != fingerprint(study):
        raise ValueError("review queue belongs to a different study revision")
    items = reviews["items"]
    if type(items) is not list or not items:
        raise ValueError("no reviews supplied")
    rows: dict[str, Query] = {
        row["id"]: {**row, "grades": row["grades"].copy()} for row in study["queries"]
    }
    pools: dict[str, set[str]] = {}
    for item in items:
        if type(item) is not dict or item.keys() != {"query", "document", "grade"}:
            raise ValueError("review item expects query, document and grade")
        qid = identifier(item["query"], "review query")
        doc = identifier(item["document"], "review document")
        if qid not in rows or doc in rows[qid]["grades"]:
            raise ValueError("unknown query or repeated judgment")
        if qid not in pools:
            pools[qid] = {d for run in rows[qid]["runs"].values() for d in run}
        if doc not in pools[qid]:
            raise ValueError("document outside the retrieval pool")
        rows[qid]["grades"][doc] = integer(item["grade"], 0, 4, "review grade")
    result: Study = {**study, "queries": list(rows.values())}
    validate(result)
    return result
