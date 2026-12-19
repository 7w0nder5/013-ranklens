import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from ranklens import compare, read_study
from ranklens.__main__ import main
from ranklens.contract import parse, validate
from ranklens.output import html
from ranklens.trec import load_trec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Contract(unittest.TestCase):
    def example(self):
        return read_study(EXAMPLES / "demo.json")

    def test_bad_json(self):
        for raw in (
            b'{"v":1,"v":2}',
            b'{"a":{"x":1,"x":2}}',
            b"NaN",
            b"Infinity",
            b"[1,]",
            b"\xff",
            b"[" * 4000 + b"]" * 4000,
        ):
            with self.subTest(raw=raw[:25]), self.assertRaises(ValueError):
                parse(raw)

    def test_fields(self):
        for field, val in (
            ("id", " bad"),
            ("id", "\u202e"),
            ("id", "OPS-02"),
            ("slice", None),
            ("grades", {"x": True}),
            ("grades", {"x": 1.0}),
            ("grades", {"x": 5}),
            ("grades", {"x": 0}),
            ("runs", {"keyword": [], "Hybrid": []}),
            ("runs", {"keyword": ["x", "x"], "hybrid": []}),
            ("text", "\ud800"),
            ("unknown", "x"),
        ):
            s = self.example()
            s["queries"][0][field] = val
            with self.subTest(field=field, val=val), self.assertRaises(ValueError):
                validate(s)

    def test_config(self):
        for args in (
            {"margin": float("nan")},
            {"margin": True},
            {"k": 0},
            {"k": 1.0},
            {"min_queries": 29},
            {"max_lost_rate": -1},
            {"require_judged": 1},
        ):
            with self.assertRaises(ValueError):
                compare(self.example(), "keyword", "hybrid", **args)
        for system in ("keyword", "Hybrid", "hybrid "):
            with self.assertRaises(ValueError):
                compare(self.example(), "keyword", system)

    def test_escape(self):
        s = self.example()
        attack = "</script><script>alert(1)</script>&"
        s["queries"][0]["text"] = attack
        r = compare(s, "keyword", "hybrid")
        data = html(r)
        self.assertNotIn(attack, data)
        self.assertIn("\\u003c/script\\u003e", data)
        self.assertNotIn("__RANKLENS_DATA__", data)
        self.assertNotIn("innerHTML", data)

    def test_precise_ids(self):
        s = self.example()
        s["queries"][0]["runs"]["hybrid"] = ["Restore", "RESTORE"]
        r = compare(s, "keyword", "hybrid")
        self.assertEqual(next(row for row in r["rows"] if row["id"] == "OPS-01")["trial"]["hit"], 0)


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.study = EXAMPLES / "demo.json"
        self.check = ["compare", self.study, "keyword", "hybrid"]

    def invoke(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main([str(x) for x in args])

    def test_end_to_end(self):
        page = self.folder / "结果.html"
        report = self.folder / "report.json"
        self.assertEqual(self.invoke(*self.check, "--html", page, "--json", report), 0)
        self.assertIn("知识库", page.read_text(encoding="utf-8"))
        result = json.loads(report.read_bytes())
        self.assertEqual(result["summary"]["n"], 12)
        self.assertIn(result["sha256"], page.read_text(encoding="utf-8"))
        self.assertEqual(self.invoke(*self.check, "--margin", 0), 2)
        self.assertEqual(self.invoke(*self.check, "--require-judged"), 2)
        self.assertEqual(self.invoke(*self.check, "--margin", "nan"), 2)

    def test_exclusive(self):
        f = self.folder / "original"
        f.write_bytes(b"original")
        page = self.folder / "page"
        self.assertEqual(self.invoke(*self.check, "--html", page, "--json", f), 2)
        self.assertEqual(f.read_bytes(), b"original")
        self.assertFalse(page.exists())
        self.assertEqual(self.invoke(*self.check, "--html", page, "--json", page), 2)
        self.assertFalse(page.exists())

    def test_fuse(self):
        path = self.folder / "fused.json"
        self.assertEqual(self.invoke("fuse", self.study, "RRF", "keyword", "hybrid", "-o", path), 0)
        self.assertEqual(self.invoke("compare", path, "keyword", "RRF"), 0)
        self.assertEqual(self.invoke("compare", path, "keyword", "rrf"), 2)

    def test_trec(self):
        path = self.folder / "import.json"
        self.assertEqual(
            self.invoke(
                "trec",
                EXAMPLES / "qrels.txt",
                EXAMPLES / "a.run",
                EXAMPLES / "b.run",
                "--evidence",
                "synthetic",
                "--name",
                "test",
                "-o",
                path,
            ),
            0,
        )
        s = read_study(path)
        self.assertEqual(s["queries"][1]["runs"]["new"], ["d3"])
        self.assertEqual(self.invoke("compare", path, "old", "new"), 0)

    def test_trec_invalid(self):
        path = self.folder / "bad.run"
        for data in (
            "q1 Q0 d1 1 1 B",
            "q1 Q0 d1 2 1 B\nq2 Q0 d3 1 1 B",
            "q1 Q0 d1 1 0 B\nq1 Q0 d2 2 1 B\nq2 Q0 d3 1 1 B",
            "q1 Q0 d1 1 nan B\nq2 Q0 d3 1 1 B",
            "q1 Q0 d1 1 1 B\nq2 Q0 d3 1 1 C",
            "q1 Q0 d1 1 1 B\nq2 Q0 d3 1 1 B\nq2 Q0 d4 1 0 B",
        ):
            path.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trec(
                    EXAMPLES / "qrels.txt",
                    [EXAMPLES / "a.run", path],
                    name="test",
                    evidence="measured",
                )

    def test_review(self):
        path = self.folder / "queue.json"
        result = self.folder / "new.json"
        self.assertEqual(
            self.invoke("queue", self.study, "keyword", "hybrid", "--limit", 2, "-o", path), 0
        )
        reviews = json.loads(path.read_bytes())
        self.assertEqual(len(reviews["items"]), 2)
        self.assertEqual(self.invoke("apply", self.study, path, "-o", result), 2)
        self.assertFalse(result.exists())
        for item in reviews["items"]:
            item["grade"] = 0
        path.write_text(json.dumps(reviews), encoding="utf-8")
        self.assertEqual(self.invoke("apply", self.study, path, "-o", result), 0)
        self.assertEqual(self.invoke("apply", result, path, "-o", self.folder / "stale"), 2)

    def test_reference_guards_population(self):
        data = read_study(self.study)
        data["queries"].reverse()
        row = data["queries"][0]
        row["runs"]["hybrid"] = []
        updated = self.folder / "changed.json"

        def run():
            updated.write_text(json.dumps(data), encoding="utf-8")
            return self.invoke("compare", updated, "keyword", "hybrid", "--reference", self.study)

        self.assertEqual(run(), 0)
        for field, value in (("slice", "changed"), ("grades", {"doc": 1}), ("text", "")):
            original = row[field]
            row[field] = value
            self.assertEqual(run(), 2)
            row[field] = original
        row["runs"]["keyword"].append("extra")
        self.assertEqual(run(), 2)
        data["queries"].pop(0)
        self.assertEqual(run(), 2)

    def test_cli_gate_statuses(self):
        path = self.folder / "study.json"
        data = read_study(self.study)
        data["evidence"] = "measured"
        data["queries"] = [{**data["queries"][1], "id": str(i)} for i in range(60)]
        for rank, status in ((["warmup", "profiling"], 0), ([], 1)):
            for q in data["queries"]:
                q["runs"]["hybrid"] = rank
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(
                self.invoke("compare", path, "keyword", "hybrid", "--margin", 0), status
            )

    def test_invalid_does_not_publish(self):
        bad = self.folder / "bad"
        bad.write_bytes(b"not-json")
        out = self.folder / "out"
        self.assertEqual(self.invoke("compare", bad, "A", "B", "--html", out), 2)
        self.assertFalse(out.exists())
