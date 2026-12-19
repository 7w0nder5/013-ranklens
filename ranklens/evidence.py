"""Planning and label uncertainty diagnostics. These never alter release gates."""

import math

from .contract import MAX_QUERIES, integer
from .judgments import influences
from .schema import Row
from .statistics import lost_upper


def additional_queries(n: int, losses: int, budget: float, minimum: int = 30) -> int | None:
    """Minimum additional observations assuming no more losses. Not a stopping rule."""
    integer(n, 1, MAX_QUERIES, "n")
    integer(losses, 0, n, "losses")
    integer(minimum, 30, MAX_QUERIES, "minimum")
    if type(budget) not in (int, float) or not 0 <= budget <= 1:
        raise ValueError("invalid loss budget")
    low = max(n, minimum)
    if lost_upper(losses, low) <= budget:
        return low - n
    if lost_upper(losses, MAX_QUERIES) > budget:
        return None
    high = MAX_QUERIES
    while high - low > 1:
        mid = (low + high) // 2
        if lost_upper(losses, mid) <= budget:
            high = mid
        else:
            low = mid
    return high - n


def graded_range(row: Row, k: int, max_grade: int) -> tuple[float, float]:
    """Extrema over every completion of missing pooled grades in 0..max_grade.

    For fixed grade counts, decreasing weights maximize the numerator.
    A grade g contributes one layer of size 2**(j-1) for each j <= g.
    Nested prefix counts across layers are optimized by a suffix-max DP.
    """
    integer(k, 1, 1000, "k")
    integer(max_grade, 1, 4, "max_grade")
    grades = row["grades"]
    if max(grades.values()) > max_grade:
        raise ValueError("max_grade cannot be lower than an existing grade")
    weights = influences(row["before"], row["after"], grades)
    if not weights:
        return row["delta"], row["delta"]
    discounts = [0.0]
    for rank in range(1, k + 1):
        discounts.append(discounts[-1] + 1 / math.log2(rank + 1))
    counts = [sum(v >= g for v in grades.values()) for g in range(1, max_grade + 1)]
    ideal = math.fsum(2**i * discounts[min(k, c)] for i, c in enumerate(counts))
    width = len(weights) + 1

    def extreme(sign: int) -> float:
        gains = [0.0]
        for w in sorted((sign * x for x in weights.values()), reverse=True):
            gains.append(gains[-1] + w)
        low, high = -1.0, 1.0
        for _ in range(48):
            ratio = (low + high) / 2
            best = [0.0] * width
            for layer, known in enumerate(counts):
                # The previous layer may include at least as many unknowns.
                for m in range(width - 2, -1, -1):
                    best[m] = max(best[m], best[m + 1])
                for m in range(width):
                    best[m] += 2**layer * (gains[m] - ratio * discounts[min(k, known + m)])
            if sign * row["delta"] * ideal + max(best) >= 0:
                low = ratio
            else:
                high = ratio
        return high

    return -extreme(-1), extreme(1)
