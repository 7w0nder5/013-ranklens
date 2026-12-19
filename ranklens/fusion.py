"""Rank-only fusion. All arithmetic affecting ties is rational."""

from fractions import Fraction

from .contract import MAX_RANK, identifier, integer, validate
from .schema import Query, Study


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
