import itertools
import math
import random
import unittest

from ranklens import compare, fuse
from ranklens.judgments import apply_reviews, review_queue
from ranklens.statistics import lost_upper, paired_interval


def fixture(n=1):
    return {
        "version": 1,
        "name": "测试",
        "evidence": "measured",
        "queries": [
            {
                "id": str(i),
                "slice": "a",
                "text": "",
                "grades": {"x": 1},
                "runs": {"A": ["x"], "B": ["x"]},
            }
            for i in range(n)
        ],
    }


class Metrics(unittest.TestCase):
    def test_graded_and_cutoff(self):
        s = fixture()
        s["queries"][0].update(
            grades={"x": 1, "y": 2, "z": 0}, runs={"A": ["z", "x", "y"], "B": ["y", "x"]}
        )
        result = compare(s, "A", "B", k=2)["summary"]
        self.assertAlmostEqual(result["base"]["ndcg"], 1 / (3 * math.log2(3) + 1))
        self.assertEqual(result["base"]["recall"], 0.5)
        self.assertEqual(result["base"]["mrr"], 0.5)
        self.assertEqual(result["base"]["hit"], 1)
        self.assertEqual(set(result["trial"].values()), {1})

    def test_empty_counts_as_miss(self):
        s = fixture(2)
        s["queries"][0]["runs"]["B"] = []
        stats = compare(s, "A", "B")["summary"]
        self.assertEqual(set(stats["trial"].values()), {0.5})
        self.assertEqual(stats["lost_hits"], 1)
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (0, 1, 1))

    def test_query_permutation(self):
        s = fixture(33)
        for r in s["queries"][:8]:
            r["runs"]["A"] = []
        a = compare(s, "A", "B")
        s["queries"].reverse()
        b = compare(s, "A", "B")
        self.assertEqual(a["summary"], b["summary"])
        self.assertEqual(a["rows"], b["rows"])
        self.assertNotEqual(a["sha256"], b["sha256"])

    def test_rrf_symmetric_tie_and_depth(self):
        s = fixture()
        s["queries"][0]["runs"] = {"A": ["x", "X", "q"], "B": ["X", "x"]}
        for sources in (["A", "B"], ["B", "A"]):
            out = fuse(s, "fusion", sources, depth=2)
            self.assertEqual(out["queries"][0]["runs"]["fusion"], ["X", "x"])
        self.assertNotIn("fusion", s["queries"][0]["runs"])

    def test_invalid_fusion(self):
        for name, sources in (("A", ["A", "B"]), ("C", ["B", "B"]), ("C", ["A", "b"])):
            with self.assertRaises(ValueError):
                fuse(fixture(), name, sources)


class Gate(unittest.TestCase):
    def test_synthetic_never_authorizes(self):
        s = fixture(100)
        s["evidence"] = "synthetic"
        self.assertEqual(compare(s, "A", "B", margin=0)["gate"]["status"], "inconclusive")

    def test_small_and_zero_losses(self):
        for size, status in ((29, "inconclusive"), (58, "inconclusive"), (59, "pass")):
            self.assertEqual(compare(fixture(size), "A", "B", margin=0)["gate"]["status"], status)
        self.assertEqual(compare(fixture(), "A", "B")["gate"]["status"], "disabled")

    def test_per_slice(self):
        s = fixture(200)
        for r in s["queries"][:60]:
            r["slice"] = "b"
        for r in s["queries"][:4]:
            r["runs"]["B"] = []
        gate = compare(s, "A", "B", margin=0.1)["gate"]
        self.assertEqual(gate["status"], "fail")
        self.assertTrue(any("slice 'b'" in x for x in gate["reasons"]))

    def test_empty_baseline_and_trial(self):
        s = fixture(100)
        for row in s["queries"]:
            row["runs"] = {"A": [], "B": []}
        self.assertEqual(compare(s, "A", "B", margin=0)["gate"]["status"], "inconclusive")

    def test_rare_slice(self):
        s = fixture(101)
        s["queries"][0]["slice"] = "tail"
        self.assertEqual(compare(s, "A", "B", margin=0)["gate"]["status"], "inconclusive")

    def test_lower_bound_blocks_optimistic_mean(self):
        s = fixture(100)
        for row in s["queries"][:10]:
            row["runs"]["B"] = ["y", "x"]
        report = compare(s, "A", "B", margin=0.04)
        self.assertGreater(report["summary"]["delta"]["ndcg"], -0.04)
        self.assertEqual(report["gate"]["status"], "inconclusive")

    def test_require_judged(self):
        s = fixture(100)
        s["queries"][0]["runs"]["B"].append("unjudged")
        self.assertEqual(
            compare(s, "A", "B", margin=0, require_judged=True)["gate"]["status"], "inconclusive"
        )

    def test_exact_binomial_cdf(self):
        for n in range(1, 32):
            for x in range(n):
                p = lost_upper(x, n)
                cdf = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x + 1))
                self.assertAlmostEqual(cdf, 0.05, places=12)
            self.assertEqual(lost_upper(n, n), 1.0)

    def test_bootstrap(self):
        self.assertEqual(paired_interval([-1, 1]), [-1, 1])
        self.assertEqual(paired_interval([0, 0, 0]), [0, 0])


class Judgments(unittest.TestCase):
    def test_against_exhaustive_labeling(self):
        rng = random.Random(17)
        for _ in range(80):
            s = fixture()
            row = s["queries"][0]
            row["grades"] = {"x": 3, "z": 0, "outside": 1}
            k = rng.randint(1, 5)
            row["runs"] = {t: rng.sample("xzabcde", rng.randint(0, 7)) for t in ("A", "B")}
            result = compare(s, "A", "B", k=k)["summary"]
            values = []
            for flags in itertools.product([0, 1], repeat=5):
                row["grades"].update(dict(zip("abcde", flags, strict=True)))
                # Only the pooled unknowns are allowed to vary.
                pooled = set(row["runs"]["A"][:k] + row["runs"]["B"][:k])
                for doc in set("abcde") - pooled:
                    row["grades"][doc] = 0
                values.append(compare(s, "A", "B", k=k)["summary"]["delta"]["ndcg"])
            self.assertAlmostEqual(result["judgment_range"][0], min(values))
            self.assertAlmostEqual(result["judgment_range"][1], max(values))

    def test_queue_roundtrip(self):
        s = fixture()
        s["queries"][0]["runs"]["B"] = ["u", "v", "x"]
        reviews = review_queue(compare(s, "A", "B"))
        self.assertEqual([item["document"] for item in reviews["items"]], ["u", "v"])
        with self.assertRaises(ValueError):
            apply_reviews(s, reviews)
        for item in reviews["items"]:
            item["grade"] = 1
        updated = apply_reviews(s, reviews)
        self.assertEqual(compare(updated, "A", "B")["summary"]["unjudged"], 0)
        with self.assertRaises(ValueError):
            apply_reviews(updated, reviews)
        self.assertEqual(s["queries"][0]["grades"], {"x": 1})

    def test_no_overwrite_or_foreign_doc(self):
        s = fixture()
        r = compare(s, "A", "B")
        for doc in ("x", "outside"):
            with self.assertRaises(ValueError):
                apply_reviews(
                    s,
                    {"sha256": r["sha256"], "items": [{"query": "0", "document": doc, "grade": 0}]},
                )
