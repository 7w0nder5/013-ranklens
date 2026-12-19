"""Paired, query-level uncertainty estimates, independent of model scores."""

import math
from random import Random

DRAWS = 4000


def paired_interval(deltas: list[float]) -> list[float]:
    """Two-sided percentile interval, nearest ranks 100 and 3900 of 4000."""
    n = len(deltas)
    if min(deltas) == max(deltas):
        return [deltas[0], deltas[0]]
    sample = Random(13).choices
    estimates = sorted(math.fsum(sample(deltas, k=n)) / n for _ in range(DRAWS))
    return [estimates[DRAWS // 40 - 1], estimates[39 * DRAWS // 40 - 1]]


def lost_upper(count: int, n: int) -> float:
    """One-sided 95% exact binomial upper bound by CDF inversion."""
    if count == n:
        return 1.0
    if count == 0:
        return -math.expm1(math.log(0.05) / n)
    # Search only above the sample proportion. The PMF terms then decrease
    # towards zero as we step downwards from count to 0.
    log_choose = math.log(math.comb(n, count))
    low, high = count / n, 1.0
    for _ in range(54):
        p = (low + high) / 2
        if p == low or p == high:
            break
        mass = math.exp(log_choose + count * math.log(p) + (n - count) * math.log1p(-p))
        cdf = mass
        for j in range(count, 0, -1):
            mass *= j * (1 - p) / ((n - j + 1) * p)
            cdf += mass
            if cdf > 0.05 or mass == 0:
                break
        if cdf > 0.05:
            low = p
        else:
            high = p
    return high
