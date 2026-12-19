"""Verify a private relation run against its manifest and exhaustive small cases."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

from experiments.relations import check
from ranklens import compare, read_study
from ranklens.analysis import _row
from ranklens.contract import fingerprint, parse, read_bytes, validate
from ranklens.robustness import extremes, sensitivity


def verify(folder, audit, reference):
    raw = (folder / "census.json").read_bytes()
    check(raw == reference.read_bytes(), "aggregate differs from the recorded reproduction")
    result = json.loads(raw)
    check(
        result["semantics"] == "archived_relation" and not result["original_release_authorized"],
        "incorrect scope",
    )
    check(
        result["policy"]
        == {
            "k": 10,
            "margin": 0.02,
            "max_lost_rate": 0.05,
            "min_queries": 30,
            "require_judged": True,
        },
        "policy changed",
    )
    for name, source in (("scifact", "SciFact"), ("nfcorpus", "NFCorpus-source")):
        study = read_study(audit / f"{source}-study.json")
        meta = result["datasets"][name]
        ledger = load(folder / f"{name}-relations.json", meta["ledger_sha256"])
        proofs = load(folder / f"{name}-witnesses.json", meta["witness_file_sha256"])
        check(
            ledger["source_study_sha256"] == fingerprint(study) == meta["reference_sha256"],
            "study mismatch",
        )
        check(
            ledger["matrix_sha256"] == proofs["matrix_sha256"] == meta["matrix_sha256"],
            "matrix mismatch",
        )
        queue = parse(read_bytes(audit / f"{name}-queue.json"))
        check(
            queue.keys() == {"sha256", "items"}
            and queue["sha256"] == fingerprint(study)
            and len(queue["items"]) == meta["review_pool_pairs"]
            and all(item.keys() == {"query", "document", "grade"} for item in queue["items"]),
            "invalid frozen queue",
        )
        if name == "scifact":
            base = ledger["observations"]
        pending = {(r["query"], r["document"]) for r in queue["items"] if r["grade"] is None}
        check(len(pending) == meta["review_pool_pairs"] == len(proofs["pairs"]), "changed coverage")
        disputed = defaultdict(set)
        for i, d in proofs["disputed_edges"]:
            disputed[i].add(d)
        for pair in proofs["pairs"]:
            i, d = pair["query"], pair["document"]
            check(
                (i, d) in pending and pair["published_conflict"] == (d in disputed[i]),
                "unexpected witness",
            )
            pending.remove((i, d))
            q = proofs["queries"][i]
            if name == "scifact":
                value = int(d in {str(x) for x in q["cited_doc_ids"]})
            else:
                parents = proofs["targets"][d]["incoming_direct_pages"]
                via = set(q["internal_fields"]).intersection(parents)
                check(sorted(via) == pair["via"], "path mismatch")
                value = 2 if q["page"] in parents else int(bool(via))
            check(
                value == pair["archived_relation"] == ledger["observations"][i][d],
                "relation mismatch",
            )
        check(not pending, "incomplete witnesses")
        measured = {
            **study,
            "name": f"Archive only · {name} · source relations",
            "queries": [{**q, "grades": ledger["observations"][q["id"]]} for q in study["queries"]],
        }
        check(fingerprint(measured) == meta["archive_study_sha256"], "projection drift")
        for system in ("WidePool", "Window"):
            before = compare(study, "BM25", system, **result["policy"])
            after = compare(measured, "BM25", system, **result["policy"])
            entry = meta["comparisons"][system]
            check(
                before["gate"] == entry["original_gate"]
                and before["summary"]["unjudged"] == entry["original_unjudged"],
                "original gate changed",
            )
            check(
                all(after[k] == entry[k] for k in ("summary", "slices", "gate")),
                "archive comparison changed",
            )
            if name == "nfcorpus":
                pairs = {tuple(p) for p in proofs["disputed_edges"]}
                check(
                    sensitivity(after, pairs) == entry["dispute_sensitivity"],
                    "sensitivity mismatch",
                )
                affected = {
                    i
                    for i, q in proofs["queries"].items()
                    if any(u.startswith(("http://", "https://")) for u in q["unresolved"])
                }
                check(
                    sensitivity(
                        after, pairs, open_queries=affected, universe=set(proofs["targets"])
                    )
                    == entry["open_link_stress"],
                    "stress mismatch",
                )
                exhaustive(measured, system, disputed)
        print(name, len(proofs["pairs"]), "witnesses checked")
    stats = result["supplementary_scifact"]
    ledger = load(folder / "additional-relations.json", stats["ledger_sha256"])
    combined = read_study(audit / "Combined-study.json")
    check(ledger["source_study_sha256"] == fingerprint(combined), "combined study mismatch")
    extra = ledger["observations"]
    check(len(extra) == 275 and not base.keys() & extra.keys(), "supplementary overlap")
    grades = base | extra
    for subset in ("additional", "combined"):
        study = {
            **combined,
            "name": f"Archive only · SciFact · {subset} citations",
            "queries": [
                {**q, "grades": grades[q["id"]]}
                for q in combined["queries"]
                if subset == "combined" or q["id"] in extra
            ],
        }
        for system in ("WidePool", "Window"):
            r = compare(study, "BM25", system, **result["policy"])
            check(
                {k: r[k] for k in ("summary", "slices", "gate", "sha256")} == stats[subset][system],
                "supplementary comparison changed",
            )
    print("supplementary cohorts verified")


def load(path, digest):
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == digest, "artifact mismatch")
    obj = json.loads(data)
    check(obj["semantics"] == "archived_relation", "missing scope")
    try:
        validate(obj)
    except ValueError:
        return obj
    raise ValueError("relation artifact could be ingested as a study")


def exhaustive(study, system, disputed):
    n = cases = 0
    for q in study["queries"]:
        docs = sorted(disputed[q["id"]])
        if not 1 <= len(docs) <= 15:
            continue
        n += 1
        expected = extremes(_row(q, "BM25", system, 10), set(docs), 10)
        minimum, lost = 1, 0
        for bits in itertools.product((0, 1), repeat=len(docs)):
            g = q["grades"] | dict(zip(docs, bits, strict=True))
            row = _row({**q, "grades": g}, "BM25", system, 10)
            minimum = min(minimum, row["delta"])
            lost = max(lost, int(row["base"]["hit"] > row["trial"]["hit"]))
            cases += 1
        check(abs(minimum - expected[0]) < 1e-12 and lost == expected[1], "exhaustive mismatch")
    check((n, cases) == (25, 41716), "exhaustive coverage changed")
    print(system, n, "queries", cases, "resolutions checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "audit", "reference"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    verify(args.folder, args.audit, args.reference)
