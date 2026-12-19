"""Worst-case statistics for disputed binary edges, including off-list edges."""

import math
from collections import defaultdict
from typing import TypedDict

from .analysis import _dcg
from .contract import identifier
from .judgments import bounds, influences
from .schema import Report, Row
from .statistics import lost_upper, paired_interval


class Envelope(TypedDict):
    n: int
    variable_edges: int
    worst_delta: float
    worst_lower: float
    most_lost: int
    highest_upper: float
    within_budgets: bool


def extremes(
    row: Row, disputed: set[str], k: int, *, possible_new: set[str] | None = None
) -> tuple[float, int]:
    """Min nDCG delta and max hit losses, possibly under different resolutions."""
    before, after = row["before"], row["after"]
    grades = row["grades"]
    if row["unjudged"] or any(grades.get(d) != 1 for d in disputed):
        raise ValueError("complete pool and explicit grade-one edges required")
    if possible_new is not None:
        if any(grades.get(d, 0) != 0 for d in possible_new):
            raise ValueError("new edges must be absent from the measured graph")
        disputed = disputed | possible_new
    fixed = {d: g for d, g in grades.items() if d not in disputed}
    positives = {d for d, g in fixed.items() if g}
    if not positives:
        raise ValueError("need a fixed positive")
    ideal = _dcg(sorted(fixed.values(), reverse=True)[:k])
    delta = (
        _dcg([fixed.get(d, 0) for d in after]) - _dcg([fixed.get(d, 0) for d in before])
    ) / ideal
    weights = dict.fromkeys(disputed, 0.0)
    weights.update(influences(before, after, fixed))
    minimum = bounds(weights, len(positives), k, ideal, delta)[0]
    # To lose a hit we must be able to turn off every trial hit while
    # preserving a fixed baseline hit or a baseline-only disputed hit.
    possible = not positives.intersection(after) and bool(
        positives.intersection(before) or disputed.intersection(before).difference(after)
    )
    return minimum, int(possible)


def sensitivity(
    report: Report,
    disputes: set[tuple[str, str]],
    *,
    open_queries: set[str] | None = None,
    universe: set[str] | None = None,
) -> dict[str, Envelope]:
    """Analyze a compare() result. Never authorizes release or changes any judgment."""
    gate = report["gate"]
    if gate["status"] == "disabled" or not gate["require_judged"]:
        raise ValueError("an enabled full-judgment comparison is required")
    if open_queries and (not universe or not open_queries <= {r["id"] for r in report["rows"]}):
        raise ValueError("open queries require known queries and a target universe")
    by_query: dict[str, set[str]] = defaultdict(set)
    for qid, doc in disputes:
        by_query[identifier(qid, "query")].add(identifier(doc, "document"))
    groups: dict[str, list[tuple[float, int, int, bool]]] = defaultdict(list)
    for row in report["rows"]:
        docs = by_query.pop(row["id"], set())
        possible = set()
        if open_queries and row["id"] in open_queries and universe:
            if not row["grades"].keys() <= universe:
                raise ValueError("target universe excludes a measured document")
            possible = universe - {d for d, grade in row["grades"].items() if grade}
        low, lost = extremes(row, docs, report["k"], possible_new=possible)
        hit = any(row["grades"][d] and d not in docs for d in row["before"] + row["after"])
        value = (low, lost, len(docs) + len(possible), hit)
        groups["overall"].append(value)
        groups["slice " + row["slice"]].append(value)
    if by_query:
        raise ValueError("unknown query in disputes")
    result: dict[str, Envelope] = {}
    for key, values in groups.items():
        n = len(values)
        deltas = [v[0] for v in values]
        worst = math.fsum(deltas) / n
        lower = paired_interval(deltas)[0]
        losses = sum(v[1] for v in values)
        upper = lost_upper(losses, n)
        result[key] = {
            "n": n,
            "variable_edges": sum(v[2] for v in values),
            "worst_delta": worst,
            "worst_lower": lower,
            "most_lost": losses,
            "highest_upper": upper,
            "within_budgets": (
                n >= gate["min_queries"]
                and any(v[3] for v in values)
                and min(worst, lower) >= -gate["margin"]
                and upper <= gate["max_lost_rate"]
            ),
        }
    return result
