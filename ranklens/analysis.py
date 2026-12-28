"""Compare two fixed systems under the same judgments and cutoff."""

import math
from collections import defaultdict

from .contract import MAX_QUERIES, fingerprint, integer, validate_pair
from .judgments import bounds, influences
from .schema import Gate, Metrics, Query, Report, Row, Study, Summary
from .statistics import lost_upper, paired_interval


def hit_curve(
    study: Study, baseline: str, challenger: str, *, k: int = 10, bounds: bool = False
) -> list[dict[str, int]]:
    """Count known hit changes and optionally bound them over missing judgments."""
    validate_pair(study, baseline, challenger, k)
    if type(bounds) is not bool:
        raise ValueError("bounds must be boolean")
    lost = [0] * (k + 2)
    gained = [0] * (k + 2)
    limits = {
        key: [0] * (k + 2)
        for key in ("lost_min", "lost_max", "gained_min", "gained_max")
        if bounds
    }

    def first_hit(query: Query, system: str) -> int:
        for rank, doc in enumerate(query["runs"][system], 1):
            if rank > k:
                break
            if query["grades"].get(doc, 0) > 0:
                return rank
        return k + 1

    def missing(query: Query, system: str, hit: int) -> dict[str, int]:
        return {
            doc: i
            for i, doc in enumerate(query["runs"][system][: hit - 1], 1)
            if doc not in query["grades"]
        }

    for query in study["queries"]:
        before = first_hit(query, baseline)
        after = first_hit(query, challenger)
        if bounds:
            # An unknown helps only while the other list has no known hit
            # and that same document is absent there. Keep ranks in order.
            left = missing(query, baseline, before)
            right = missing(query, challenger, after)
            _hit_limits(before, after, left, right, limits["lost_min"], limits["lost_max"])
            _hit_limits(after, before, right, left, limits["gained_min"], limits["gained_max"])
        if before == after:
            continue
        # Only cutoffs between the two first hits see a change.
        counts = lost if before < after else gained
        counts[min(before, after)] += 1
        counts[max(before, after)] -= 1

    rows = []
    for depth in range(1, k + 1):
        lost[depth] += lost[depth - 1]
        gained[depth] += gained[depth - 1]
        row = {"k": depth, "lost": lost[depth], "gained": gained[depth]}
        for key, series in limits.items():
            series[depth] += series[depth - 1]
            row[key] = series[depth]
        rows.append(row)
    return rows


def _hit_limits(
    hit: int,
    other_hit: int,
    unknown: dict[str, int],
    other_unknown: dict[str, int],
    minimum: list[int],
    maximum: list[int],
) -> None:
    """Add depths where only the first run hits, definitely or possibly."""
    stop = next(iter(other_unknown.values()), other_hit)
    if hit < stop:
        minimum[hit] += 1
        minimum[stop] -= 1
    # Merge overlapping possible-hit intervals on the fly. A query can
    # count only once at a given cutoff, even with many missing labels.
    covered = 0
    for doc, start in unknown.items():
        if start >= other_hit:
            break
        stop = other_unknown.get(doc, other_hit)
        start = max(start, covered)
        if start < stop:
            maximum[start] += 1
            maximum[stop] -= 1
            covered = stop
    start = max(hit, covered)
    if start < other_hit:
        maximum[start] += 1
        maximum[other_hit] -= 1


def _metrics(ranking: list[str], grades: dict[str, int], ideal: float, positives: int) -> Metrics:
    gains = [grades.get(doc, 0) for doc in ranking]
    hits = [rank for rank, grade in enumerate(gains, 1) if grade > 0]
    return {
        "ndcg": _dcg(gains) / ideal,
        "recall": len(hits) / positives,
        "mrr": 1 / hits[0] if hits else 0.0,
        "hit": float(bool(hits)),
    }


def _dcg(gains: list[int]) -> float:
    return math.fsum((2**x - 1) / math.log2(i + 2) for i, x in enumerate(gains))


def _row(query: Query, baseline: str, challenger: str, k: int) -> Row:
    grades = query["grades"]
    ideal = _dcg(sorted(grades.values(), reverse=True)[:k])
    positives = sum(x > 0 for x in grades.values())
    before = query["runs"][baseline][:k]
    after = query["runs"][challenger][:k]
    base = _metrics(before, grades, ideal, positives)
    trial = _metrics(after, grades, ideal, positives)
    delta = trial["ndcg"] - base["ndcg"]
    weights = influences(before, after, grades)
    return {
        "id": query["id"],
        "text": query["text"],
        "slice": query["slice"],
        "grades": grades,
        "before": before,
        "after": after,
        "base": base,
        "trial": trial,
        "delta": delta,
        "unjudged": len(weights),
        "judgment_range": bounds(weights, positives, k, ideal, delta),
    }


def _summary(rows: list[Row]) -> Summary:
    n = len(rows)
    deltas = [row["delta"] for row in rows]
    wins = sum(x > 0 for x in deltas)
    losses = sum(x < 0 for x in deltas)
    lost = sum(row["base"]["hit"] > row["trial"]["hit"] for row in rows)
    keys = rows[0]["base"]
    return {
        "base": {key: math.fsum(row["base"][key] for row in rows) / n for key in keys},
        "trial": {key: math.fsum(row["trial"][key] for row in rows) / n for key in keys},
        "delta": {
            key: math.fsum(row["trial"][key] - row["base"][key] for row in rows) / n for key in keys
        },
        "n": n,
        "wins": wins,
        "ties": n - wins - losses,
        "losses": losses,
        "ci": paired_interval(deltas),
        "lost_hits": lost,
        "lost_upper": lost_upper(lost, n),
        "unjudged": sum(row["unjudged"] for row in rows),
        "judgment_range": [math.fsum(row["judgment_range"][i] for row in rows) / n for i in (0, 1)],
    }


def _gate(
    evidence: str,
    overall: Summary,
    slices: dict[str, Summary],
    margin: float | None,
    max_lost_rate: float,
    minimum: int,
    require_judged: bool,
) -> Gate:
    result: Gate = {
        "status": "disabled",
        "margin": margin if margin is not None else 0,
        "min_queries": minimum,
        "max_lost_rate": max_lost_rate,
        "reasons": [],
        "require_judged": require_judged,
    }
    if margin is None:
        return result
    if evidence != "measured":
        result["status"] = "inconclusive"
        result["reasons"] = ["Synthetic data cannot authorize a release."]
        return result
    failures, uncertain = [], []
    if require_judged and overall["unjudged"]:
        uncertain.append("incomplete judgments in the top-k union")
    groups = [("overall", overall)]
    if len(slices) > 1:
        groups.extend((f"slice {s!r}", stats) for s, stats in slices.items())
    for label, stats in groups:
        if stats["n"] < minimum:
            uncertain.append(f"{label}: fewer than {minimum} queries")
            continue
        if stats["base"]["hit"] == stats["trial"]["hit"] == 0:
            uncertain.append(f"{label}: neither system retrieved a known positive")
        if stats["delta"]["ndcg"] < -margin:
            failures.append(f"{label}: observed nDCG loss exceeds margin")
        elif stats["ci"][0] < -margin:
            uncertain.append(f"{label}: lower nDCG bound below threshold")
        if stats["lost_hits"] / stats["n"] > max_lost_rate:
            failures.append(f"{label}: observed hit losses exceed budget")
        elif stats["lost_upper"] > max_lost_rate:
            uncertain.append(f"{label}: hit-loss upper bound exceeds budget")
    result["status"] = "fail" if failures else "inconclusive" if uncertain else "pass"
    result["reasons"] = failures + uncertain
    return result


def compare(
    study: Study,
    baseline: str,
    challenger: str,
    *,
    k: int = 10,
    margin: float | None = None,
    max_lost_rate: float = 0.05,
    min_queries: int = 30,
    require_judged: bool = False,
) -> Report:
    """Produce a JSON-compatible report. A margin explicitly enables the gate."""
    validate_pair(study, baseline, challenger, k)
    integer(min_queries, 30, MAX_QUERIES, "min_queries")
    if type(require_judged) is not bool:
        raise ValueError("require_judged must be boolean")
    for value in ([margin] if margin is not None else []) + [max_lost_rate]:
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("budgets must be finite proportions in [0, 1]")
    rows = [
        _row(q, baseline, challenger, k) for q in sorted(study["queries"], key=lambda q: q["id"])
    ]
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["slice"]].append(row)
    overall = _summary(rows)
    slices = {s: _summary(group) if len(groups) > 1 else overall for s, group in groups.items()}
    return {
        "version": 1,
        "name": study["name"],
        "evidence": study["evidence"],
        "sha256": fingerprint(study),
        "k": k,
        "baseline": baseline,
        "challenger": challenger,
        "gate": _gate(
            study["evidence"], overall, slices, margin, max_lost_rate, min_queries, require_judged
        ),
        "summary": overall,
        "slices": slices,
        "rows": rows,
    }
