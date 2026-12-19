"""Frozen transfer to SciFact test claims with SciFact-Open citation metadata."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ranklens import compare, rerank

from .network import predict
from .scifact import augment, dataset, retrieve, save

ORIGINAL = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
METADATA = "8151419a85d7dabe076c0b38d9cf4cb96ad59dec3c3b1be1781b2b75c1d93195"


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected file fingerprint: {path.name}")


def metadata(path):
    # Verify the individual member so a byte-range download is sufficient.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name == "data/claims_metadata.jsonl":
                if not member.isfile() or member.size != 105777:
                    raise ValueError("unexpected metadata member")
                raw = archive.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != METADATA:
                    raise ValueError("unexpected metadata fingerprint")
                return list(map(json.loads, raw.splitlines()))
    raise ValueError("missing citation metadata")


def load_claims(original):
    verify(original, ORIGINAL)
    with tarfile.open(original) as source:
        return {
            part: {
                str(c["id"]): c
                for c in map(json.loads, source.extractfile(f"data/claims_{part}.jsonl"))
            }
            for part in ("train", "dev", "test")
        }


def select(claims, meta):
    used = {c["claim"] for split in ("train", "dev") for c in claims[split].values()}
    rows = {}
    for row in sorted(meta, key=lambda x: x["id"]):
        qid = str(row["id"])
        text = claims["test"][qid]["claim"]
        if qid in claims["train"] or qid in claims["dev"] or qid in rows:
            raise ValueError("overlapping query IDs")
        if text in used:
            continue
        used.add(text)
        rows[qid] = (text, {str(doc): 1 for doc in row["cited_doc_ids"]})
    return rows


@threadpool_limits.wrap(limits=1)
def run(folder, weights, output):
    corpus, _, train, test = dataset(folder / "scifact.zip")
    claims = load_claims(folder / "scifact-original.tar.gz")
    for split, labels in (("train", train), ("dev", test)):
        citation_labels = {
            q: {str(doc): 1 for doc in row["cited_doc_ids"]} for q, row in claims[split].items()
        }
        if citation_labels != labels:
            raise ValueError(f"{split} does not reproduce the reference citation task")
    meta = metadata(folder / "scifact-prefix.gz")
    rows = select(claims, meta)
    seen = {d for q, rel in train.items() if q not in {"871", "1291"} for d in rel}
    docs = sorted(corpus)
    titles = [corpus[d]["title"] for d in docs]
    texts = [corpus[d]["title"] + " " + corpus[d]["text"] for d in docs]
    verify(weights, "7a7cb12f5d65354de5ecb29164ffe8e96526513fa5377c846c85cc0972844b90")
    model = [np.asarray(x, dtype=float) for x in json.loads(weights.read_bytes())]
    if [m.shape for m in model] != [(16, 16), (16,), (16,)]:
        raise ValueError("wrong model shape")
    first, pools, features = retrieve(titles, texts, [x[0] for x in rows.values()])
    queries = []
    for i, (qid, x) in enumerate(zip(rows, augment(features), strict=True)):
        grades = rows[qid][1]
        if not grades or set(grades) - corpus.keys():
            raise ValueError("unresolvable citation")
        score = predict(model, x)
        if not np.isfinite(score).all():
            raise ValueError("invalid prediction")
        wide = pools[i][np.argsort(-score, kind="stable")]
        queries.append(
            {
                "id": qid,
                "text": "",
                "slice": "seen" if seen.intersection(grades) else "unseen",
                "grades": grades,
                "runs": {"BM25": [docs[d] for d in first[i]], "WidePool": [docs[d] for d in wide]},
            }
        )
    study = rerank(
        {
            "version": 1,
            "evidence": "measured",
            "name": "SciFact citation holdout",
            "queries": queries,
        },
        "Window",
        "BM25",
        "WidePool",
    )
    save(output, study)
    print(f"{len(rows)} of {len(meta)} claims retained")
    for system in ("WidePool", "Window"):
        report = compare(study, "BM25", system, margin=0.02)
        print(system, report["gate"])
        for group, stats in report["slices"].items():
            print(group, stats["n"], stats["lost_hits"], stats["lost_upper"], stats["ci"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archives, args.weights, args.output)
