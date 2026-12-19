"""Reproduce closed archival relations, independently of the open human review queues."""

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

from ranklens import compare, read_study
from ranklens.contract import fingerprint, parse, read_bytes
from ranklens.output import encode
from ranklens.robustness import sensitivity

from .audit import NFC, POLICY, judgments
from .holdout import METADATA, ORIGINAL, load_claims, metadata, select, verify
from .links import link_graph
from .relations import census, check, citations, links
from .scifact import dataset, save


def store_relations(output, name, study, info, reference):
    # Never export a Study or a Queue. A relation ledger cannot be ingested
    # by apply, consensus, compare or the human review interface.
    ledger = {
        "semantics": "archived_relation",
        "source_study_sha256": reference,
        "matrix_sha256": info["matrix_sha256"],
        "relation": "direct=2, one-hop=1, no archived path=0"
        if name == "nfcorpus"
        else "cited=1, not listed=0",
        "scope": "All edges plus explicit measurements for the entire BM25 and WidePool top-ten union",
        "observations": {q["id"]: q["grades"] for q in study["queries"]},
    }
    file = output / f"{name}-relations.json"
    save(file, ledger)
    return hashlib.sha256(file.read_bytes()).hexdigest()


CITANCES = "a12af8640b5079dc6ceccbf1a31e755b28158643ddd1928f91b92caa0c388704"
STUDIES = {
    "scifact": (
        "SciFact",
        "69022b581e812a2571e06295ced490c3810bdacd4a69bc59ac1f12fafa35f2cf",
        3798,
    ),
    "nfcorpus": (
        "NFCorpus-source",
        "8016b3a3fe755ed369b548f7734cc40cd627495a03d2d93d181a6bb18b65329d",
        3172,
    ),
}


def frozen(folder, name):
    stem, digest, count = STUDIES[name]
    study = read_study(folder / f"{stem}-study.json")
    check(fingerprint(study) == digest, "changed study, labels, slices or rankings")
    known = {q["id"]: q["grades"] for q in study["queries"]}
    pool = {
        q["id"]: set(q["runs"]["BM25"][:10]) | set(q["runs"]["WidePool"][:10])
        for q in study["queries"]
    }
    expected = {(i, d) for i, docs in pool.items() for d in docs - known[i].keys()}
    queue = parse(read_bytes(folder / f"{name}-queue.json"))
    check(queue.keys() == {"sha256", "items"} and queue["sha256"] == digest, "queue mismatch")
    check(len(queue["items"]) == len(expected) == count, "incomplete pool")
    for r in queue["items"]:
        check(
            r.keys() == {"query", "document", "grade"} and r["grade"] is None,
            "need untouched queue",
        )
        pair = r["query"], r["document"]
        check(pair in expected, "duplicate or foreign pair")
        expected.remove(pair)
    return study, known, pool


def scientific(folder, known, pool):
    corpus, queries, _, labels = dataset(folder / "scifact.zip")
    check(known == labels, "original SciFact qrels changed")
    archive = folder / "scifact-original.tar.gz"
    verify(archive, ORIGINAL)
    with tarfile.open(archive) as tar:

        def records(path, key="id"):
            data = list(map(json.loads, tar.extractfile(path)))
            result = {str(r[key]): r for r in data}
            check(len(result) == len(data), "duplicate source ID")
            return result

        dev = records("data/claims_dev.jsonl")
        train = records("data/claims_train.jsonl")
        papers = records("data/corpus.jsonl", "doc_id")
        check(
            papers.keys() == corpus.keys()
            and all(papers[d]["title"] == corpus[d]["title"] for d in corpus),
            "corpus mismatch",
        )
        check(dev.keys() == known.keys() and not dev.keys() & train.keys(), "claim mismatch")
        check(all(queries[i]["text"] == dev[i]["claim"] for i in dev), "claim text changed")
        folds = [
            [
                records(f"data/cross_validation/fold_{j}/claims_{split}_{j}.jsonl")
                for split in ("train", "dev")
            ]
            for j in range(1, 6)
        ]
    rows, info = citations(train | dev, folds, set(corpus), known, pool)
    check(
        {i: {d: g for d, g in grades.items() if g} for i, grades in rows.items()} == labels,
        "citation identity mismatch",
    )
    context = folder / "claims_with_citances.jsonl"
    verify(context, CITANCES)
    contexts = defaultdict(list)
    for line in context.read_bytes().splitlines():
        record = json.loads(line)
        for claim in record["claims"]:
            contexts[claim["text"]].append({k: record[k] for k in ("s2orc_id", "citance")})
    proofs = {
        i: {
            "cited_doc_ids": dev[i]["cited_doc_ids"],
            "exact_contexts": contexts[dev[i]["claim"]],
            "validation_fold": next(j for j, (_, part) in enumerate(folds, 1) if i in part),
        }
        for i in known
    }
    info["queries_with_exact_context"] = sum(len(p["exact_contexts"]) == 1 for p in proofs.values())
    info["verified_cv_partitions"] = len(folds)
    info["cv_claims"] = len(train) + len(dev)
    return rows, info, set(), proofs, {}


def nutrition(folder, known, pool):
    corpus, _, _, labels = dataset(folder / "nfcorpus.zip", "nfcorpus")
    path = folder / "nfcorpus.tar.gz"
    verify(path, NFC)
    with tarfile.open(path) as tar:
        docs, pages, _ = link_graph(tar)
        direct, seen = set(), set()
        for part in ("train", "dev", "test"):
            extended = judgments(tar, f"nfcorpus/{part}.3-2-1.qrel")
            original = judgments(tar, f"nfcorpus/{part}.2-1-0.qrel")
            ids = {i for i, d in extended}
            check(not ids & seen, "overlapping source splits")
            seen.update(ids)
            check({p: v - 1 for p, v in extended.items() if v > 1} == original, "scale mismatch")
            direct.update((pages[i][1], d) for (i, d), v in original.items() if v == 2)
        check(
            original == {(i, d): v for i, row in labels.items() for d, v in row.items()},
            "different test labels",
        )
    rows, info, reverse, sources, unresolved = links(docs, pages, direct, set(corpus), known, pool)
    observed = {(i, d): v for i, r in rows.items() for d, v in r.items() if v}
    check(original.items() <= observed.items(), "lost a published edge")
    disputed = observed.keys() - original.keys()
    check(
        all(extended.get(pair) == observed[pair] == 1 for pair in disputed),
        "unexplained extra edge",
    )
    check(
        len(disputed) == 543 and sum(d in pool[i] for i, d in disputed) == 16, "dispute set changed"
    )
    info["marginal_without_path"] = sum(
        v == 1 and pair[0] in known and pair not in disputed for pair, v in extended.items()
    )
    info["conflict_queries"] = len({i for i, d in disputed})
    proofs = {
        i: {"page": u, "internal_fields": sorted(adj), "unresolved": unresolved[i]}
        for i, (u, adj) in sources.items()
    }
    targets = {
        d: {"url": docs[d], "incoming_direct_pages": sorted(parents)}
        for d, parents in sorted(reverse.items())
    }
    return rows, info, disputed, proofs, targets


def supplementary(folder, audit, output, original, policy):
    """Repeat the pre-existing combined experiment without replacing the main cohort."""
    combined = read_study(audit / "Combined-study.json")
    check(
        fingerprint(combined) == "1b832bb2a0d898eb154c46c64729d7d719878e1f5f7af8a6c06669fb8d80e40c",
        "changed combined cohort",
    )
    base = {q["id"]: q for q in original["queries"]}
    meta = metadata(folder / "scifact-prefix.gz")
    selected = select(load_claims(folder / "scifact-original.tar.gz"), meta)
    universe = set(dataset(folder / "scifact.zip")[0])
    extra = [q for q in combined["queries"] if q["id"] not in base]
    known = {q["id"]: q["grades"] for q in extra}
    check(
        len(known) == 275 and known == {i: r[1] for i, r in selected.items()},
        "holdout citation mismatch",
    )
    inverted = {d: set() for d in universe}
    for record in meta:
        i = str(record["id"])
        if i in known:
            for d in record["cited_doc_ids"]:
                inverted[str(d)].add(i)
    pool = {q["id"]: set(q["runs"]["BM25"][:10]) | set(q["runs"]["WidePool"][:10]) for q in extra}
    grades, stats = census(
        universe,
        {i: (set(selected[i][1]), set()) for i in known},
        inverted,
        {i: (i, set()) for i in known},
        known,
        pool,
        citation=True,
    )
    grades.update({i: q["grades"] for i, q in base.items()})
    for subset, rows in (("additional", extra), ("combined", combined["queries"])):
        study = {
            **combined,
            "name": f"Archive only · SciFact · {subset} citations",
            "queries": [{**q, "grades": grades[q["id"]]} for q in rows],
        }
        if subset == "additional":
            stats["ledger_sha256"] = store_relations(
                output, subset, study, stats, fingerprint(combined)
            )
        stats[subset] = {}
        for system in ("WidePool", "Window"):
            r = compare(study, "BM25", system, **policy)
            check(r["summary"]["unjudged"] == 0, "incomplete supplementary pool")
            stats[subset][system] = {k: r[k] for k in ("summary", "slices", "gate", "sha256")}

    return stats


def run(folder, audit, output):
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "semantics": "archived_relation",
        "scope": "finite archived relations only",
        "archives_sha256": {
            f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for f in (
                "scifact.zip",
                "nfcorpus.zip",
                "nfcorpus.tar.gz",
                "scifact-original.tar.gz",
                "claims_with_citances.jsonl",
            )
        },
        "original_reviews_completed": False,
        "original_release_authorized": False,
        "metadata_member_sha256": METADATA,
        "relation_definitions": {
            "scifact": "Published citation membership in claims_dev. Not-listed is not a relevance judgment.",
            "nfcorpus": "Direct medical URL or one internal hop within the frozen crawl. Conflicts retained. No path is not a relevance judgment.",
        },
        "policy": {**POLICY, "require_judged": True},
        "datasets": {},
    }
    for name, measure in (("scifact", scientific), ("nfcorpus", nutrition)):
        source, known, pool = frozen(audit, name)
        rows, info, disputes, proofs, targets = measure(folder, known, pool)
        measured = {
            **source,
            "name": f"Archive only · {name} · source relations",
            "queries": [{**q, "grades": rows[q["id"]]} for q in source["queries"]],
        }
        evidence = []
        for i in sorted(pool):
            for d in sorted(pool[i] - known[i].keys()):
                item = {
                    "query": i,
                    "document": d,
                    "archived_relation": rows[i][d],
                    "published_conflict": (i, d) in disputes,
                }
                if targets:
                    item["via"] = sorted(
                        set(proofs[i]["internal_fields"]) & set(targets[d]["incoming_direct_pages"])
                    )
                evidence.append(item)
        info["review_pool_pairs"] = len(evidence)
        info["review_pool_relations"] = sum(bool(r["archived_relation"]) for r in evidence)
        info["conflicts"] = len(disputes)
        info["pool_conflicts"] = sum(r["published_conflict"] for r in evidence)
        info["reference_sha256"] = fingerprint(source)
        info["archive_study_sha256"] = fingerprint(measured)
        info["witnesses_sha256"] = hashlib.sha256(encode(evidence).encode()).hexdigest()
        save(
            output / f"{name}-witnesses.json",
            {
                "scope": result["scope"],
                "semantics": result["semantics"],
                "matrix_sha256": info["matrix_sha256"],
                "queries": proofs,
                "targets": targets,
                "pairs": evidence,
                "disputed_edges": sorted(disputes),
            },
        )
        info["ledger_sha256"] = store_relations(output, name, measured, info, fingerprint(source))
        info["witness_file_sha256"] = hashlib.sha256(
            (output / f"{name}-witnesses.json").read_bytes()
        ).hexdigest()
        info["disputes_sha256"] = hashlib.sha256(encode(sorted(disputes)).encode()).hexdigest()
        info["comparisons"] = {}
        for system in ("WidePool", "Window"):
            prior = compare(source, "BM25", system, **result["policy"])
            report = compare(measured, "BM25", system, **result["policy"])
            check(not report["summary"]["unjudged"], "incomplete relation measurement")
            check(report["summary"]["n"] == len(known), "query population changed")
            for a, b in zip(prior["rows"], report["rows"], strict=True):
                check(
                    all(a[k] == b[k] for k in ("id", "slice", "before", "after")), "ranking changed"
                )

            entry = {k: report[k] for k in ("summary", "slices", "gate")}
            entry["original_gate"] = prior["gate"]
            entry["original_unjudged"] = prior["summary"]["unjudged"]
            if disputes:
                entry["dispute_sensitivity"] = sensitivity(report, disputes)
                affected = {
                    i
                    for i, proof in proofs.items()
                    if any(u.startswith(("http://", "https://")) for u in proof["unresolved"])
                }
                entry["open_link_stress"] = sensitivity(
                    report, disputes, open_queries=affected, universe=set(targets)
                )
                info["pool_pairs_in_affected_queries"] = sum(
                    r["query"] in affected for r in evidence
                )
            info["comparisons"][system] = entry
            print(
                name,
                system,
                "original",
                prior["gate"]["status"],
                "archive",
                entry["gate"]["status"],
                "unmeasured_relations",
                entry["summary"]["unjudged"],
                "ndcg",
                entry["summary"]["delta"]["ndcg"],
            )
        result["datasets"][name] = info
        if name == "scifact":
            result["supplementary_scifact"] = supplementary(
                folder, audit, output, measured, result["policy"]
            )
    save(output / "census.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archives", "audit", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.archives, args.audit, args.output)
