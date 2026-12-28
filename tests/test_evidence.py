import copy
import itertools
import random
import unittest

from ranklens import compare, rerank, rerank_window
from ranklens.consensus import consensus
from ranklens.evidence import additional_queries, graded_range
from ranklens.judgments import review_queue
from ranklens.statistics import lost_upper


def fixture():
    return {
        "version": 1,
        "name": "probe",
        "evidence": "synthetic",
        "queries": [
            {
                "id": "q",
                "text": "",
                "slice": "all",
                "grades": {"a": 1, "z": 0},
                "runs": {"a": ["a", "b", "c", "d"], "b": ["x", "b", "y", "z"]},
            }
        ],
    }


class Window(unittest.TestCase):
    def test_fixed_set_and_tail(self):
        rng = random.Random(378)
        for _ in range(500):
            k = rng.randint(1, 12)
            base = rng.sample(list("abcdefghijklmnop"), rng.randrange(17))
            trial = rng.sample(list("abcdefghijklmnop"), rng.randrange(17))
            actual = rerank_window(base, trial, k)
            self.assertEqual(set(actual[:k]), set(base[:k]))
            self.assertEqual(actual[k:], base[k:])
            self.assertEqual(
                [doc for doc in actual[:k] if doc in trial],
                [doc for doc in trial if doc in base[:k]],
            )
            self.assertEqual(
                [doc for doc in actual[:k] if doc not in trial],
                [doc for doc in base[:k] if doc not in trial],
            )

    def test_does_not_inspect_labels(self):
        s = fixture()
        first = rerank(s, "w", "a", "b", k=3)
        self.assertNotIn("w", s["queries"][0]["runs"])
        s["queries"][0]["grades"] = {"c": 4}
        second = rerank(s, "w", "a", "b", k=3)
        self.assertEqual(first["queries"][0]["runs"], second["queries"][0]["runs"])
        self.assertEqual(first["queries"][0]["runs"]["w"], ["b", "a", "c", "d"])
        # Preserving membership does not bypass the ranking metric.
        self.assertLess(compare(first, "a", "w", k=3)["summary"]["delta"]["ndcg"], 0)

    def test_invalid_inputs(self):
        for a, b, k in ((["x", "x"], [], 1), ([], ["x", "x"], 1), ([], [], True), ([], [], 0)):
            with self.assertRaises(ValueError):
                rerank_window(a, b, k)
        with self.assertRaises(ValueError):
            rerank(fixture(), "b", "a", "b")


class Evidence(unittest.TestCase):
    def test_planning(self):
        self.assertEqual(additional_queries(104, 2, 0.05), 20)
        self.assertEqual(additional_queries(104, 1, 0.05), 0)
        self.assertEqual(additional_queries(30, 0, 0.05), 29)
        self.assertIsNone(additional_queries(100, 0, 0))
        for losses in range(8):
            extra = additional_queries(30, losses, 0.04)
            self.assertLessEqual(lost_upper(losses, 30 + extra), 0.04)
            self.assertGreater(lost_upper(losses, 29 + extra), 0.04)

    def test_graded_bounds_against_exhaustive_assignments(self):
        rng = random.Random(61)
        for ceiling in (1, 2, 3, 4):
            for k in (1, 2, 4):
                s = fixture()
                q = s["queries"][0]
                q["grades"] = {"a": ceiling, "z": 0, "outside": 1}
                q["runs"] = {t: rng.sample(list("abczx"), 4) for t in "ab"}
                initial = compare(s, "a", "b", k=k)["rows"][0]
                lo, hi = graded_range(initial, k, ceiling)
                pool = set(initial["before"] + initial["after"]) - q["grades"].keys()
                deltas = []
                for values in itertools.product(range(ceiling + 1), repeat=len(pool)):
                    q["grades"].update(dict(zip(sorted(pool), values, strict=True)))
                    deltas.append(compare(s, "a", "b", k=k)["rows"][0]["delta"])
                self.assertAlmostEqual(lo, min(deltas), places=11)
                self.assertAlmostEqual(hi, max(deltas), places=11)
                if ceiling == 1:
                    self.assertAlmostEqual(lo, initial["judgment_range"][0])
                    self.assertAlmostEqual(hi, initial["judgment_range"][1])

    def test_invalid_grade_ceiling(self):
        s = fixture()
        s["queries"][0]["grades"]["a"] = 3
        row = compare(s, "a", "b")["rows"][0]
        with self.assertRaises(ValueError):
            graded_range(row, 10, 2)

    def test_graded_bounds_with_asymmetric_runs_and_feasible_negative_extrema(self):
        from ranklens.analysis import _row

        rng = random.Random(566)
        for _ in range(50):
            q = fixture()["queries"][0]
            ceiling = rng.randint(1, 4)
            k = rng.randint(1, 6)
            q["runs"] = {t: rng.sample(list("abcxz"), rng.randint(0, 5)) for t in "ab"}
            q["grades"]["a"] = ceiling
            q["grades"]["outside"] = rng.randint(1, ceiling)
            row = _row(q, "a", "b", k)
            lo, hi = graded_range(row, k, ceiling)
            pool = sorted(set(row["before"] + row["after"]) - q["grades"].keys())
            deltas = []
            for grades in itertools.product(range(ceiling + 1), repeat=len(pool)):
                q["grades"].update(zip(pool, grades, strict=True))
                deltas.append(_row(q, "a", "b", k)["delta"])
            self.assertAlmostEqual(lo, min(deltas), places=11)
            self.assertAlmostEqual(hi, max(deltas), places=11)


class DoubleReview(unittest.TestCase):
    def setUp(self):
        self.study = fixture()
        self.first = review_queue(compare(self.study, "a", "b", k=3))
        for item in self.first["items"]:
            item["grade"] = 1

    def merge(self, second):
        return consensus(self.study, "a", "b", self.first, second, k=3, max_grade=2)

    def test_complete_unordered(self):
        second = copy.deepcopy(self.first)
        second["items"].reverse()
        merged = self.merge(second)
        self.assertEqual(compare(merged, "a", "b", k=3)["summary"]["unjudged"], 0)
        self.assertEqual(self.study, fixture())

    def test_reject_partial_stale_and_conflicting(self):
        for mutation in (
            "partial",
            "stale",
            "duplicate",
            "outside",
            "disagreement",
            "boolean",
            "scale",
            "blank",
        ):
            other = copy.deepcopy(self.first)
            items = other["items"]
            if mutation == "partial":
                items.pop()
            elif mutation == "stale":
                other["sha256"] = "stale"
            elif mutation == "duplicate":
                items.append(items[0])
            elif mutation == "outside":
                items[0]["document"] = "d"
            elif mutation == "disagreement":
                items[0]["grade"] = 2
            elif mutation == "boolean":
                items[0]["grade"] = True
            elif mutation == "scale":
                items[0]["grade"] = 3
            else:
                items[0]["grade"] = None
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.merge(other)
        self.assertEqual(self.study, fixture())
