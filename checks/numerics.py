"""Optional numerical cross-checks against independent implementations."""

import math
import unittest

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import ndcg_score

from experiments.network import fit, objective, predict
from ranklens.analysis import _metrics
from ranklens.statistics import lost_upper


class Oracles(unittest.TestCase):
    def test_exact_upper(self):
        for n in (1, 3, 29, 59, 101, 300, 3000, 10000):
            for x in {0, 1, n // 10, n // 2, n - 1, n}:
                ci = binomtest(x, n, alternative="less").proportion_ci(method="exact")
                self.assertAlmostEqual(lost_upper(x, n), ci.high, places=10)

    def test_ndcg(self):
        rng = np.random.default_rng(12)
        for _ in range(250):
            n = int(rng.integers(2, 60))
            grades = rng.integers(0, 5, size=n)
            grades[0] = 1
            order = rng.permutation(n)
            k = int(rng.integers(1, n + 1))
            gains = 2**grades - 1
            scores = np.zeros(n)
            scores[order] = np.arange(n, 0, -1)
            oracle = ndcg_score(gains[None, :], scores[None, :], k=k)
            ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:k]))
            actual = _metrics(order[:k], dict(enumerate(grades)), ideal, sum(grades > 0))
            self.assertAlmostEqual(actual["ndcg"], oracle, places=12)

    def test_gradient(self):
        rng = np.random.default_rng(22)
        params = [rng.normal(size=shape) for shape in ((4, 6), (6,), (6,))]
        good, other = rng.normal(size=(2, 12, 4))
        _, gradients = objective(params, good, other)
        for param, gradient in zip(params, gradients, strict=True):
            for pos in np.ndindex(param.shape):
                old = param[pos]
                param[pos] = old + 1e-5
                plus, _ = objective(params, good, other)
                param[pos] = old - 1e-5
                minus, _ = objective(params, good, other)
                param[pos] = old
                self.assertAlmostEqual((plus - minus) / 2e-5, gradient[pos], places=8)

    def test_fit(self):
        good, other = np.ones((10, 2)), np.zeros((10, 2))
        model, losses = fit(good, other)
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(np.all(predict(model, good) > predict(model, other)))


if __name__ == "__main__":
    unittest.main()
