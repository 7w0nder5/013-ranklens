"""Rank-only fusion. All arithmetic affecting ties is rational."""

from fractions import Fraction

from .contract import MAX_RANK, identifier, integer, validate
from .schema import Query, Study


def rerank_window(baseline: list[str], preference: list[str], k: int) -> list[str]:
    """Permute the first k baseline IDs. Missing preferences retain relative order."""
    integer(k, 1, MAX_RANK, "k")
    for ranking in (baseline, preference):
        if type(ranking) is not list or len(ranking) > MAX_RANK:
            raise ValueError("expected a ranked list with at most 1000 entries")
        for doc in ranking:
            identifier(doc, "document")
        if len(set(ranking)) != len(ranking):
            raise ValueError("repeated document")
    positions = {doc: i for i, doc in enumerate(preference)}
    head = sorted(baseline[:k], key=lambda d: positions.get(d, len(preference)))
    return head + baseline[k:]


def rerank(study: Study, name: str, baseline: str, preference: str, *, k: int = 10) -> Study:
    """Add a label-blind fixed-window reranker. The guarantee applies only at k."""
    systems = validate(study)
    for key in (name, baseline, preference):
        identifier(key, "system")
    if name in systems or len(systems) == 32:
        raise ValueError("new system name and space required")
    if baseline == preference or {baseline, preference} - systems:
        raise ValueError("choose two distinct existing runs")
    rows: list[Query] = []
    for row in study["queries"]:
        runs = row["runs"]
        order = rerank_window(runs[baseline], runs[preference], k)
        rows.append({**row, "runs": {**runs, name: order}})
    return {**study, "queries": rows}


def fuse(
    study: Study,
    name: str,
    sources: tuple[str, ...] | list[str],
    *,
    constant: int = 60,
    depth: int = 100,
) -> Study:
    """Return a new study with an equal-weight reciprocal rank fusion run."""
    systems = validate(study)
    identifier(name, "fusion name")
    if name in systems or len(systems) == 32:
        raise ValueError("fusion needs a new system name and space in runs")
    if not isinstance(sources, (tuple, list)) or len(sources) < 2:
        raise ValueError("provide at least two source names")
    for source in sources:
        identifier(source, "source")
    if len(set(sources)) != len(sources) or not set(sources) <= systems:
        raise ValueError("fusion requires distinct, existing sources")
    integer(constant, 1, 10000, "constant")
    integer(depth, 1, MAX_RANK, "depth")
    weights = [Fraction(1, constant + rank) for rank in range(1, MAX_RANK + 1)]
    rows: list[Query] = []
    for row in study["queries"]:
        scores: dict[str, Fraction] = {}
        for source in sources:
            for doc, weight in zip(row["runs"][source], weights, strict=False):
                scores[doc] = scores.get(doc, 0) + weight
        ranked = sorted(scores, key=lambda d: (-scores[d], d))[:depth]
        rows.append({**row, "runs": {**row["runs"], name: ranked}})
    return {**study, "queries": rows}
