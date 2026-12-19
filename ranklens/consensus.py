"""Check complete double review of a frozen top-k pool before applying any labels."""

from .contract import fingerprint, identifier, integer, validate
from .judgments import apply_reviews
from .schema import Queue, Study


def consensus(
    study: Study,
    baseline: str,
    challenger: str,
    first: Queue,
    second: Queue,
    *,
    k: int = 10,
    max_grade: int,
) -> Study:
    """Require both reviews to cover exactly the same entire pool with agreement."""
    systems = validate(study)
    integer(k, 1, 1000, "k")
    integer(max_grade, 1, 4, "max_grade")
    if baseline == challenger or {baseline, challenger} - systems:
        raise ValueError("choose two distinct existing runs")
    if any(max(q["grades"].values()) > max_grade for q in study["queries"]):
        raise ValueError("grade ceiling below known grade")
    expected = {
        (q["id"], doc)
        for q in study["queries"]
        for name in (baseline, challenger)
        for doc in q["runs"][name][:k]
        if doc not in q["grades"]
    }
    if not expected:
        raise ValueError("no unjudged pairs to import")
    digest = fingerprint(study)

    def votes(review: Queue) -> dict[tuple[str, str], int]:
        if type(review) is not dict or review.keys() != {"sha256", "items"}:
            raise ValueError("invalid review")
        if review["sha256"] != digest or type(review["items"]) is not list:
            raise ValueError("stale or invalid review")
        out: dict[tuple[str, str], int] = {}
        for item in review["items"]:
            if type(item) is not dict or item.keys() != {"query", "document", "grade"}:
                raise ValueError("invalid review item")
            pair = (identifier(item["query"], "query"), identifier(item["document"], "document"))
            if pair in out or pair not in expected:
                raise ValueError("duplicate or out-of-pool review")
            out[pair] = integer(item["grade"], 0, max_grade, "grade")
        if out.keys() != expected:
            raise ValueError(f"incomplete review: {len(expected) - len(out)} missing pairs")
        return out

    left, right = votes(first), votes(second)
    conflicts = sorted(p for p in left if left[p] != right[p])
    if conflicts:
        raise ValueError(f"{len(conflicts)} disagreements, first disputed pair {conflicts[0]!r}")
    return apply_reviews(study, first)
