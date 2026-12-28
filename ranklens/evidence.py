"""Planning and label uncertainty diagnostics. These never alter release gates."""

import math

from .contract import MAX_QUERIES, integer
from .judgments import bounds, influences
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
    if max_grade == 1:
        lo, hi = bounds(weights, counts[0], k, ideal, row["delta"])
        return lo, hi
    width = len(weights) + 1
    denominators = [
        [2**layer * discounts[min(k, known + m)] for m in range(width)]
        for layer, known in enumerate(counts)
    ]

    def extreme(sign: int) -> float:
        gains = [0.0]
        for w in sorted((sign * x for x in weights.values()), reverse=True):
            gains.append(gains[-1] + w)
        numerators = [[2**layer * g for g in gains] for layer in range(max_grade)]
        fixed = sign * row["delta"] * ideal

        def optimum(ratio: float) -> tuple[float, float]:
            # Carry the maximizing completion's numerator and denominator.
            # Descending m lets the suffix maximum use the old layer in place.
            num, den = [fixed] * width, [0.0] * width
            for ns, ds in zip(numerators, denominators, strict=True):
                best = -math.inf
                left = right = 0.0
                for m in range(width - 1, -1, -1):
                    score = num[m] - ratio * den[m]
                    if score > best:
                        best, left, right = score, num[m], den[m]
                    num[m] = left + ns[m]
                    den[m] = right + ds[m]
            i = max(range(width), key=lambda j: num[j] - ratio * den[j])
            return num[i], den[i]

        # The all-zero completion provides a feasible starting ratio. If
        # F(r)=max(N-rD), no completion can beat r by more than F(r)/ideal.
        low, high = sign * row["delta"], 1.0
        for _ in range(12):
            num, den = optimum(low)
            high = min(high, low + max(0.0, num - low * den) / ideal)
            low = max(low, num / den)
            if high - low <= 1e-13:
                return high
        # Retain bounded work even on a sequence of nearly tied completions.
        for _ in range(48):
            ratio = (low + high) / 2
            num, den = optimum(ratio)
            if num >= ratio * den:
                low = ratio
            else:
                high = ratio
        return high

    return -extreme(-1), extreme(1)
