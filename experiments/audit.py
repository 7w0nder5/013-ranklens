"""Fixed-policy replication with both cohorts, direct source checks and full review pools."""

import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path

from ranklens import compare, read_study, rerank
from ranklens.contract import check_reference
from ranklens.evidence import additional_queries, graded_range
from ranklens.judgments import apply_reviews, review_queue
from ranklens.output import encode, html, publish

from .holdout import load_claims, verify
from .links import trace_nf, trace_scifact
from .scifact import dataset, save

NFC = "e2325ace35d02185a22e96bb52e72e62f2caf45a4975757c81a1c4087d8c59e9"
POLICY = {"k": 10, "margin": 0.02, "max_lost_rate": 0.05, "min_queries": 30}


def judgments(source, name):
    pairs = {}
    for line in source.extractfile(name):
        qid, iteration, doc, grade = line.decode().split()
        if iteration != "0" or (qid, doc) in pairs:
            raise ValueError("invalid source judgment")
        pairs[qid, doc] = int(grade)
    return pairs


def verify_nf(study, archive, output):
    """Only explicitly listed marginal links get the official three-level grade zero."""
    verify(archive, NFC)
    labels = {(q["id"], d): v for q in study["queries"] for d, v in q["grades"].items()}
    with tarfile.open(archive) as source:
        official = judgments(source, "nfcorpus/test.2-1-0.qrel")
        extended = judgments(source, "nfcorpus/test.3-2-1.qrel")
        counts, findings = trace_nf(study, source, extended)
    save(output / "raw-links.json", findings)
    save(
        output / "discrepancies.json", [r for r in findings if r["status"] == "source-discrepancy"]
    )
    marginal = {(r["query"], r["document"]) for r in findings if r["status"] == "explicit-marginal"}
    if labels != official or official != {p: g - 1 for p, g in extended.items() if g > 1}:
        raise ValueError("BEIR and original grade maps disagree")
    if set(extended.values()) != {1, 2, 3}:
        raise ValueError("unexpected NFCorpus scale")
    queue = review_queue(compare(study, "BM25", "WidePool"), 100000)
    updates = []
    for item in queue["items"]:
        pair = (item["query"], item["document"])
        if pair in marginal:
            updates.append({**item, "grade": 0})
    patch = {"sha256": queue["sha256"], "items": updates}
    save(output / "marginal-links.json", patch)
    return apply_reviews(study, patch), counts


def combine(original, holdout):
    shared = ("BM25", "WidePool", "Window")
    rows = []
    for study in (original, holdout):
        for row in study["queries"]:
            rows.append({**row, "runs": {key: row["runs"][key] for key in shared}})
    return {**original, "name": "SciFact citations · combined", "queries": rows}


def evaluate(study, system, scale, output, name):
    report = compare(study, "BM25", system, **POLICY)
    strict = compare(study, "BM25", system, **POLICY, require_judged=True)
    ranges = [graded_range(row, 10, scale) for row in report["rows"]]
    result = {k: report[k] for k in ("summary", "slices", "gate")}
    result["strict_gate"] = strict["gate"]
    result["grade_ceiling"] = scale
    result["graded_bounds"] = [math.fsum(x[i] for x in ranges) / len(ranges) for i in (0, 1)]
    result["extra_zero_loss_queries"] = {
        key: additional_queries(group["n"], group["lost_hits"], POLICY["max_lost_rate"])
        for key, group in report["slices"].items()
    }
    if system == "Window":
        if any(set(row["before"]) != set(row["after"]) for row in report["rows"]):
            raise AssertionError("top-k membership changed")
    stem = f"{name}-{system}"
    publish(output / f"{stem}.html", html(report))
    save(output / f"{stem}.json", report)
    save(output / f"{stem}-strict.json", strict)
    publish(output / f"{stem}-strict.html", html(strict))
    return result


def run(archives, sci, nf, holdout, output):
    # Pin the exact reference exports. A changed ranking, query or slice is a
    # different experiment, even if aggregate counts happen to agree.
    verify(Path(sci), "607809d28246e9a9d88caafac56732a52295b5ac1f68e5dc9557ecf6bde7f900")
    verify(Path(nf), "38ec7175e51109af00b583de2241df2bc555961055c6847c2dfea9c2ff0a937c")
    verify(Path(holdout), "00d86743096123daec711f424383204829da2d7d31255d437f9914521e359565")
    output.mkdir(parents=True, exist_ok=False)
    sources = load_claims(archives / "scifact-original.tar.gz")["dev"]
    cited = {q: {str(d): 1 for d in row["cited_doc_ids"]} for q, row in sources.items()}
    original = read_study(sci)
    if cited != {q["id"]: q["grades"] for q in original["queries"]}:
        raise ValueError("SciFact citation identity mismatch")
    reference = read_study(nf)
    studies = {}
    for name, data in (("SciFact", original), ("NFCorpus", reference)):
        with_window = rerank(data, "Window", "BM25", "WidePool")
        check_reference(with_window, data, "BM25")
        studies[name] = with_window
        save(output / f"{name}-study.json", with_window)
    studies["Holdout"] = read_study(holdout)
    if len(studies["Holdout"]["queries"]) != 275:
        raise ValueError("holdout population changed")
    for cohort in (studies["SciFact"], studies["Holdout"]):
        if cohort["evidence"] != "measured" or any(
            q["slice"] not in {"seen", "unseen"} for q in cohort["queries"]
        ):
            raise ValueError("cohort is not a measured SciFact study")
    studies["Combined"] = combine(studies["SciFact"], studies["Holdout"])
    citation_trace = trace_scifact(original, sources)
    save(output / "citation-audit.json", citation_trace)
    studies["NFCorpus-source"], counts = verify_nf(
        studies["NFCorpus"], archives / "nfcorpus.tar.gz", output
    )
    save(output / "NFCorpus-source-study.json", studies["NFCorpus-source"])
    save(output / "Combined-study.json", studies["Combined"])
    results = {}
    for name, study in studies.items():
        scale = 2 if name.startswith("NFCorpus") else 1
        results[name] = {}
        for system in ("WidePool", "Window"):
            result = evaluate(study, system, scale, output, name)
            results[name][system] = result
            print(
                name,
                system,
                result["gate"]["status"],
                result["strict_gate"]["status"],
                result["summary"]["unjudged"],
                result["graded_bounds"],
            )
    results["source_audit"] = {
        "SciFact": {"outside_citation_list": len(citation_trace)},
        "NFCorpus": counts,
    }
    save(output / "evidence.json", results)


def packet(archives, data, collection, output):
    corpus, queries, _, labels = dataset(archives / f"{collection}.zip", collection)
    study = read_study(data)
    if labels.keys() != {q["id"] for q in study["queries"]}:
        raise ValueError("unexpected query population")
    report = compare(study, "BM25", "WidePool", **POLICY)
    queue = review_queue(report, 100000)
    if len(queue["items"]) != report["summary"]["unjudged"]:
        raise ValueError("queue would be truncated")
    # Sort independently of which system retrieved the document or its score.
    queue["items"].sort(
        key=lambda item: hashlib.sha256(encode([item["query"], item["document"]]).encode()).digest()
    )
    save(output / (collection + "-queue.json"), queue)
    ids = {item["query"] for item in queue["items"]}
    docs = {item["document"] for item in queue["items"]}
    traces = "citation-audit.json" if collection == "scifact" else "raw-links.json"
    records = json.loads((output / traces).read_bytes())
    proofs = {(r["query"], r["document"]): r for r in records}
    trace = []
    for item in queue["items"]:
        record = proofs[item["query"], item["document"]]
        if "cited_doc_ids" in record:
            trace.append(
                "原始 claims_dev.jsonl • cited_doc_ids = " + ", ".join(record["cited_doc_ids"])
            )
        else:
            trace.append(
                "页面 "
                + record["page"]
                + "\n目标 "
                + record["target"]
                + "\n中间页面 "
                + ("\n".join(record["via"]) or "归档中未发现。缺失路径不等于人工判定。")
            )
    payload = {
        **queue,
        "trace": trace,
        "name": study["name"],
        "max_grade": 1 if collection == "scifact" else 2,
        "queries": {q: queries[q]["text"] for q in sorted(ids)},
        "documents": {d: {k: corpus[d][k] for k in ("title", "text")} for d in sorted(docs)},
    }
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    if template.count("__REVIEW_DATA__") != 1:
        raise ValueError("expected a single data marker")
    safe = encode(payload).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    publish(output / (collection + "-review.html"), template.replace("__REVIEW_DATA__", safe))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("archives", "sci", "nf", "holdout", "output"):
        parser.add_argument(param, type=Path)
    args = parser.parse_args()
    run(args.archives, args.sci, args.nf, args.holdout, args.output)
    packet(args.archives, args.output / "SciFact-study.json", "scifact", args.output)
    packet(args.archives, args.output / "NFCorpus-source-study.json", "nfcorpus", args.output)
