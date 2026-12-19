import itertools
import random
import unittest

from experiments.relations import census, citations, links
from ranklens import compare
from ranklens.analysis import _row
from ranklens.robustness import extremes, sensitivity


class Archive(unittest.TestCase):
    def test_partitions_and_repeated_citation(self):
        records = {str(i): {"cited_doc_ids": [1, 1]} for i in range(5)}
        folds = [({j: r for j, r in records.items() if i != j}, {i: v}) for i, v in records.items()]
        args = ({"1", "2"}, {"0": {"1": 1}}, {"0": {"2"}})
        rows, info = citations(records, folds, *args)
        self.assertEqual(rows, {"0": {"1": 1, "2": 0}})
        self.assertEqual(info["repeated_citation_occurrences"], 1)
        with self.assertRaises(ValueError):
            citations(records, [folds[0]] * 5, *args)
        with self.assertRaises(ValueError):
            citations(records, folds[:-1], *args)

    def test_closed_projection_rejects_missing_disagreeing_or_overwritten_edges(self):
        args = ({"a", "b"}, {"q": ({"a"}, set())})
        tail = ({"q": ("q", set())}, {"q": {"a": 2}}, {"q": {"a", "b"}})
        for reverse in ({"a": {"q"}}, {"a": {"q"}, "b": {"q"}}, {"a": set(), "b": {"r"}}):
            with self.assertRaises(ValueError):
                census(*args, reverse, *tail)
        with self.assertRaises(ValueError):
            census(*args, {"a": {"q"}, "b": {"x"}}, tail[0], {"q": {"b": 1}}, tail[2])

    def test_paths_and_shared_url(self):
        def page(url, via, medical):
            return ["", url] + [""] * 6 + [via, "", "", "", medical]

        pages = {
            "q": page("q", "u,http://missing", "A"),
            "1": page("u", "", "A"),
            "2": page("u", "", "B"),
            "3": page("v", "", "C"),
        }
        edges = {("q", "a"), ("u", "a"), ("u", "b"), ("v", "c")}
        docs = {"a": "A", "b": "B", "c": "C"}
        args = (set(docs), {"q": {"a": 2}}, {"q": set(docs)})
        r, info, *_ = links(docs, pages, edges, *args)
        self.assertEqual(r, {"q": {"a": 2, "b": 1, "c": 0}})
        self.assertEqual(info["unresolved_http_urls"], 1)
        with self.assertRaises(ValueError):
            links(docs, pages, edges - {("u", "b")}, *args)


def query(before, after, grades):
    return {
        "id": "q",
        "slice": "s",
        "text": "",
        "runs": {"a": before, "b": after},
        "grades": grades,
    }


class Robustness(unittest.TestCase):
    def test_random_against_all_completions(self):
        rng = random.Random(418)
        for _ in range(120):
            pool = list("abcdefghi")
            k = rng.randint(1, 7)
            a, b = (rng.sample(pool, rng.randint(0, 9)) for _ in range(2))
            variable = rng.sample(pool, rng.randint(1, 7))
            fixed = {d: rng.randint(0, 2) for d in pool if d not in variable}
            fixed["positive"] = rng.randint(1, 3)
            old = set(variable[: len(variable) // 2])
            new = set(variable) - old
            row = _row(
                query(a, b, fixed | dict.fromkeys(old, 1) | dict.fromkeys(new, 0)), "a", "b", k
            )
            low, lost = extremes(row, old, k, possible_new=new)
            scores = []
            for bits in itertools.product((0, 1), repeat=len(variable)):
                r = _row(query(a, b, fixed | dict(zip(variable, bits, strict=True))), "a", "b", k)
                scores.append((r["delta"], r["base"]["hit"] > r["trial"]["hit"]))
            self.assertAlmostEqual(low, min(d for d, _ in scores), places=13)
            self.assertEqual(lost, any(loss for _, loss in scores))

    def test_joint_oracle_for_slices_and_bootstrap(self):
        rows = []
        for j in range(60):
            a, b = (["p", "x"], ["x", "p"]) if j % 2 == 0 else (["x", "z"], ["z", "p"])
            rows.append(
                {**query(a, b, {"p": 1, "x": 1, "z": 0}), "id": str(j), "slice": str(j % 2)}
            )
        study = {"version": 1, "name": "oracle", "evidence": "synthetic", "queries": rows}

        def evaluate(data):
            return compare(data, "a", "b", margin=0.02, max_lost_rate=0.05, require_judged=True)

        sites = [0, 31, 32]
        actual = sensitivity(evaluate(study), {(str(i), "x") for i in sites})
        expected = {key: [] for key in ("overall", "slice 0", "slice 1")}
        for bits in itertools.product((0, 1), repeat=len(sites)):
            varied = list(rows)
            for i, bit in zip(sites, bits, strict=True):
                varied[i] = {**rows[i], "grades": rows[i]["grades"] | {"x": bit}}
            r = evaluate({**study, "queries": varied})
            expected["overall"].append(r["summary"])
            for key, item in r["slices"].items():
                expected["slice " + key].append(item)
        self.assertEqual(actual.keys(), expected.keys())
        for key, values in expected.items():
            got = actual[key]
            self.assertAlmostEqual(got["worst_delta"], min(v["delta"]["ndcg"] for v in values))
            self.assertAlmostEqual(got["worst_lower"], min(v["ci"][0] for v in values))
            self.assertEqual(got["most_lost"], max(v["lost_hits"] for v in values))
            self.assertAlmostEqual(got["highest_upper"], max(v["lost_upper"] for v in values))
            self.assertEqual(
                got["within_budgets"],
                all(
                    min(v["ci"][0], v["delta"]["ndcg"]) >= -0.02 and v["lost_upper"] <= 0.05
                    for v in values
                ),
            )

    def test_outside_rank_and_fail_closed(self):
        q = query(["a"], ["b"], {"a": 1, "b": 0, "x": 1})
        study = {"version": 1, "name": "test", "evidence": "synthetic", "queries": [q]}
        report = compare(study, "a", "b", margin=0.02, require_judged=True)
        out = sensitivity(report, {("q", "x")})
        self.assertAlmostEqual(out["overall"]["worst_delta"], -1)
        self.assertFalse(out["overall"]["within_budgets"])
        for ds in [{("unknown", "x")}, {("q", "b")}, {("q", "x"), ("q", "a")}]:
            with self.assertRaises(ValueError):
                sensitivity(report, ds)
        with self.assertRaises(ValueError):
            sensitivity(report, set(), open_queries={"q"}, universe={"a"})
        with self.assertRaises(ValueError):
            sensitivity(compare(study, "a", "b"), set())
        del q["grades"]["b"]
        with self.assertRaises(ValueError):
            sensitivity(compare(study, "a", "b", margin=0.02, require_judged=True), set())
