import io
import itertools
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from ranklens import compare
from ranklens.__main__ import main
from ranklens.analysis import hit_curve
from ranklens.output import hit_changes


class HitCurve(unittest.TestCase):
    def test_missing_hit_bounds_against_shared_label_completions(self):
        # One known hit, one known miss and three unjudged documents.
        query = {"id": "q", "text": "", "slice": "all", "grades": {"p": 2, "z": 0}}
        study = {"name": "bounds", "version": 1, "evidence": "synthetic", "queries": [query]}
        runs = ["", "p", "x", "xy", "yzx", "zxyp", "yxzp", "pzy", "yzpx", "xywzp", "zwyxp"]
        completions = [{"p"} | set(docs) for docs in itertools.chain.from_iterable(
            itertools.combinations("xyw", n) for n in range(4)
        )]
        for a, b in itertools.product(runs, repeat=2):
            query["runs"] = {"A": list(a), "B": list(b)}
            rows = hit_curve(study, "A", "B", k=6, bounds=True)
            for k, row in enumerate(rows, 1):
                for key, left, right in (("lost", a, b), ("gained", b, a)):
                    outcomes = [
                        int(bool(s.intersection(left[:k])) and not s.intersection(right[:k]))
                        for s in completions
                    ]
                    self.assertEqual(row[key], outcomes[0])
                    self.assertEqual(row[key + "_min"], min(outcomes))
                    self.assertEqual(row[key + "_max"], max(outcomes))

    def test_each_depth_agrees_with_independent_comparisons(self):
        runs = [[], ["unknown"], ["a"], ["unknown", "a"], ["b", "unknown", "a"], ["a", "b"]]
        study = {
            "version": 1,
            "name": "depth",
            "evidence": "synthetic",
            "queries": [
                {
                    "id": str(i),
                    "text": "",
                    "slice": "test",
                    "grades": {"a": 2, "b": 0},
                    "runs": {"A": left, "B": right},
                }
                for i, (left, right) in enumerate(itertools.product(runs, repeat=2))
            ],
        }
        # Break symmetry so swapping the lost/gained counters fails this test.
        study["queries"] = study["queries"][3:]
        for k in (1, 2, 4):
            curve = hit_curve(study, "A", "B", k=k)
            self.assertEqual(len(curve), k)
            for depth, row in enumerate(curve, 1):
                delta = hit_changes(compare(study, "A", "B", k=depth))
                self.assertEqual(
                    row, {"k": depth, "lost": len(delta["lost"]), "gained": len(delta["gained"])}
                )
        for bad in (0, True, 1001):
            with self.assertRaises(ValueError):
                hit_curve(study, "A", "B", k=bad)

    def test_cli_counts_only(self):
        path = Path(__file__).resolve().parents[1] / "examples/demo.json"
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["curve", str(path), "keyword", "hybrid", "-k", "10"]), 0)
        rows = json.loads(output.getvalue())
        self.assertEqual(rows[0], {"k": 1, "lost": 4, "gained": 5})
        self.assertEqual(rows[1], {"k": 2, "lost": 3, "gained": 2})
        self.assertEqual(rows[-1], {"k": 10, "lost": 2, "gained": 2})
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["curve", str(path), "keyword", "hybrid", "--bounds"]), 0)
        depth = json.loads(output.getvalue())[1]
        self.assertEqual((depth["lost_min"], depth["lost_max"]), (0, 3))
        self.assertEqual((depth["gained_min"], depth["gained_max"]), (1, 2))
