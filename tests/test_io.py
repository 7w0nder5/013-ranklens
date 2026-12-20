import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ranklens import compare, read_study
from ranklens.__main__ import main
from ranklens.contract import parse, validate
from ranklens.judgments import review_queue, study_queue
from ranklens.output import encode, html, report_json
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

    def test_direct_queue_matches_report_priorities_across_cutoffs(self):
        study = self.example()
        study["queries"].reverse()
        for depth in (1, 3, 10):
            report = compare(study, "keyword", "hybrid", k=depth)
            for limit in (1, 8, 100):
                self.assertEqual(
                    study_queue(study, "keyword", "hybrid", depth, limit),
                    review_queue(report, limit),
                )
        for params in (
            ("keyword", "keyword", 3, 1),
            ("keyword", "hybrid", 0, 1),
            ("keyword", "Hybrid", 3, 1),
            ("keyword", "hybrid", 3, 0),
        ):
            with self.assertRaises(ValueError):
                study_queue(study, *params)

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

    def test_hit_changes_keep_losses_and_gains_separate_even_with_equal_hit_rates(self):
        path = self.folder / "changes.json"
        full = self.folder / "report.json"
        self.assertEqual(self.invoke(*self.check, "--hit-changes", path, "--json", full), 0)
        changes = json.loads(path.read_bytes())
        report = json.loads(full.read_bytes())
        self.assertEqual(changes["sha256"], report["sha256"])
        self.assertEqual([r["id"] for r in changes["lost"]], ["CS-04", "OPS-03"])
        self.assertEqual([r["id"] for r in changes["gained"]], ["OPS-04", "SDK-03"])
        self.assertEqual(changes["lost"][1], {"id": "OPS-03", "slice": "运维", "unjudged": 3})
        for item in changes["lost"] + changes["gained"]:
            self.assertEqual(set(item), {"id", "slice", "unjudged"})
        self.assertEqual(len(changes["lost"]), report["summary"]["lost_hits"])

    def test_hit_changes_respect_cutoff_and_leave_gate_status_intact(self):
        path = self.folder / "changes.json"
        status = self.invoke(*self.check, "--margin", 0, "-k", 1, "--hit-changes", path)
        self.assertEqual(status, 2)
        changes = json.loads(path.read_bytes())
        self.assertEqual(changes["k"], 1)
        self.assertIn("SDK-02", [item["id"] for item in changes["lost"]])
        self.assertEqual(changes["evidence"], "synthetic")

    def test_hit_change_path_conflict_prevents_other_outputs(self):
        path = self.folder / "same"
        self.assertEqual(self.invoke(*self.check, "--html", path, "--hit-changes", path), 2)
        self.assertFalse(path.exists())

    def test_streamed_reports_match_the_original_encoding(self):
        study = read_study(self.study)
        study["queries"] = [
            {**row, "id": f"{i}-{row['id']}"} for i in range(3) for row in study["queries"]
        ]
        study["queries"][0]["text"] = "</script> & 知识库"
        report = compare(study, "keyword", "hybrid")
        self.assertEqual("".join(report_json(report)), encode(report))
        safe = (
            encode(report).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        )
        self.assertIn(safe, html(report))

    def test_second_stage_failure_publishes_nothing(self):
        with (
            patch("ranklens.output.os.fsync", side_effect=[None, OSError("disk full")]),
            patch("ranklens.output.os.link") as link,
        ):
            status = self.invoke(
                *self.check, "--html", self.folder / "a", "--json", self.folder / "b"
            )
        self.assertEqual(status, 2)
        link.assert_not_called()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_late_collision_reports_published_paths_and_preserves_replacements(self):
        first, second, third = [self.folder / name for name in ("page", "report", "changes")]
        link = os.link

        def concurrent_link(src, dst):
            if dst == third:
                first.unlink()
                first.write_bytes(b"replacement")
                third.write_bytes(b"concurrent")
            link(src, dst)

        args = [*self.check, "--html", first, "--json", second, "--hit-changes", third]
        errors = io.StringIO()
        with (
            patch("ranklens.output.os.link", side_effect=concurrent_link),
            contextlib.redirect_stderr(errors),
        ):
            status = main([str(x) for x in args])
        self.assertIn("Published before failure", errors.getvalue())
        self.assertIn("page", errors.getvalue())
        self.assertIn("report", errors.getvalue())
        self.assertEqual(json.loads(second.read_bytes())["summary"]["n"], 12)
        self.assertEqual(status, 2)
        self.assertEqual(first.read_bytes(), b"replacement")
        self.assertEqual(third.read_bytes(), b"concurrent")
        self.assertEqual(set(self.folder.iterdir()), {first, second, third})

    def test_failure_never_unlinks_a_destination_even_after_an_identity_check(self):
        first, second = self.folder / "page", self.folder / "report"
        link, unlink = os.link, Path.unlink
        attempts = []

        def fail_second(src, dst):
            if dst == second:
                raise OSError("second link failed")
            link(src, dst)

        def replace_before_unlink(path, **kwargs):
            if path == first:
                # A different writer replaces the destination at the last instant.
                attempts.append(path)
                unlink(first)
                first.write_bytes(b"foreign")
            unlink(path, **kwargs)

        with (
            patch("ranklens.output.os.link", side_effect=fail_second),
            patch.object(Path, "unlink", replace_before_unlink),
        ):
            status = self.invoke(*self.check, "--html", first, "--json", second)
        self.assertEqual(status, 2)
        self.assertEqual(attempts, [])
        self.assertIn("知识库", first.read_text(encoding="utf-8"))
        self.assertEqual(list(self.folder.iterdir()), [first])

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
