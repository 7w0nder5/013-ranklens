"""Train and evaluate on a checksum-pinned BEIR archive, entirely offline."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from threadpoolctl import threadpool_limits

from .network import fit, predict

SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
DEPTH = 50


def dataset(path, collection="scifact"):
    expected = {
        "scifact": SHA256,
        "nfcorpus": "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    }[collection]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"expected original BEIR {collection} archive")
    with zipfile.ZipFile(io.BytesIO(data)) as z:

        def records(part):
            rows = map(json.loads, z.read(f"{collection}/{part}.jsonl").splitlines())
            return {r["_id"]: r for r in rows}

        def judgments(part):
            labels = {}
            tsv = z.read(f"{collection}/qrels/{part}.tsv").decode("utf-8")
            for r in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
                labels.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
            return labels

        training = judgments("train") if collection == "scifact" else {}
        return records("corpus"), records("queries"), training, judgments("test")


def bm25(texts, queries):
    vectorizer = CountVectorizer()
    counts = vectorizer.fit_transform(texts).astype(float)
    lengths = counts.sum(axis=1).A1
    df = counts.getnnz(axis=0)
    idf = np.log1p((len(texts) - df + 0.5) / (df + 0.5))
    norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
    freq = counts.data
    counts.data = 2.2 * freq / (freq + np.repeat(norm, counts.getnnz(axis=1)))
    query = vectorizer.transform(queries).sign().multiply(idf)
    return (query @ counts.T).toarray()


def tfidf(texts, queries, **kwargs):
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, **kwargs)
    index = vectorizer.fit_transform(texts)
    return (vectorizer.transform(queries) @ index.T).toarray()


def channels(titles, texts, queries):
    yield bm25(texts, queries)
    yield bm25(titles, queries)
    yield tfidf(texts, queries, ngram_range=(2, 2))
    yield tfidf(texts, queries, analyzer="char_wb", ngram_range=(4, 4))


def retrieve(titles, texts, queries):
    """Documents enter in identifier order, breaking ties reproducibly."""
    scores, ranks = [], []
    for matrix in channels(titles, texts, queries):
        order = np.argsort(-matrix, axis=1, kind="stable")[:, :DEPTH]
        rr = np.zeros_like(matrix)
        np.put_along_axis(rr, order, 1 / (61 + np.arange(DEPTH))[None, :], axis=1)
        rr[matrix <= 0] = 0
        if not scores:
            first = [row[rr[i, row] > 0] for i, row in enumerate(order)]
        ranks.append(rr)
        scores.append(matrix / np.maximum(matrix.max(axis=1, keepdims=True), 1e-12))
    total = sum(ranks)
    order = np.argsort(-total, axis=1, kind="stable")[:, :DEPTH]
    pools, features = [], []
    for i, row in enumerate(order):
        pool = row[total[i, row] > 0]
        pools.append(pool)
        features.append(
            np.column_stack([x[i, pool] for x in scores] + [61 * x[i, pool] for x in ranks])
        )
    return first, pools, features


def train(train_ids, labels, docs, pools, features, *, broad=False):
    pairs = []
    used = 0
    count = len(train_ids)
    for qid, pool, x in zip(train_ids, pools[:count], features[:count], strict=True):
        relevant = labels[qid]
        mask = np.array([docs[d] in relevant for d in pool], dtype=bool)
        if mask.any() and not mask.all():
            used += 1
            negatives = x[~mask]
            if broad:
                # Preserve the hardest comparisons and cover the bottom of the pool.
                negatives = np.vstack([negatives[:12], negatives[12::4]])
            pairs.extend((pos, neg) for pos in x[mask] for neg in negatives[: 22 if broad else 12])
    good, other = map(np.stack, zip(*pairs, strict=True))
    model, trace = fit(good, other)
    return model, {"train_queries_used": used, "pairs": len(pairs), "loss": trace}


def augment(features):
    # Invert channel RRF contributions to recover the original rank. Make
    # differences at the very top visible to a small network.
    result = []
    for x in features:
        rr = x[:, 4:]
        rank = 61 / np.where(rr > 0, rr, 1) - 60
        top = np.where(rr > 0, 1 / rank, 0)
        result.append(np.column_stack([x, top, np.sqrt(top)]))
    return result


def validation(training, docs, first, pools, features, expanded):
    """Group by exact training text so identical claims stay on one side."""
    from ranklens import compare

    dev = {q for q, text in training.items() if hashlib.sha256(text[0].encode()).digest()[0] < 51}
    fit_idx = [i for i, q in enumerate(training) if q not in dev]
    labels = {q: data[1] for q, data in training.items()}
    models = []
    for broad, matrices in ((False, features), (True, expanded)):
        params, _ = train(
            [q for q in training if q not in dev],
            labels,
            docs,
            [pools[i] for i in fit_idx],
            [matrices[i] for i in fit_idx],
            broad=broad,
        )
        models.append((params, matrices))
    rows = []
    for i, q in enumerate(training):
        if q not in dev:
            continue
        runs = {"BM25": [docs[d] for d in first[i]]}
        for name, (model, matrices) in zip(("RankNet", "WidePool"), models, strict=True):
            order = np.argsort(-predict(model, matrices[i]), kind="stable")
            runs[name] = [docs[d] for d in pools[i][order]]
        rows.append({"id": q, "text": "", "grades": labels[q], "slice": "dev", "runs": runs})
    study = {"version": 1, "name": "dev", "evidence": "measured", "queries": rows}
    return {s: compare(study, "BM25", s)["summary"] for s in ("RankNet", "WidePool")}


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


@threadpool_limits.wrap(limits=1)
def run(archive, output, *, include_text=False):
    corpus, queries, training, test = dataset(archive)
    if set(training) & set(test):
        raise ValueError("overlapping query IDs")
    test_texts = {queries[q]["text"] for q in test}
    excluded = sorted(q for q in training if queries[q]["text"] in test_texts)
    training = {q: rel for q, rel in training.items() if q not in excluded}
    docs = sorted(corpus)
    titles = [corpus[d]["title"] for d in docs]
    texts = [title + " " + corpus[d]["text"] for title, d in zip(titles, docs, strict=True)]
    ids = sorted(training) + sorted(test)
    claims = [queries[q]["text"] for q in ids]
    first, pools, features = retrieve(titles, texts, claims)
    expanded = augment(features)
    dev = validation(
        {q: (queries[q]["text"], training[q]) for q in sorted(training)},
        docs,
        first,
        pools,
        features,
        expanded,
    )
    model, stats = train(sorted(training), training, docs, pools, features)
    broad, extra = train(sorted(training), training, docs, pools, expanded, broad=True)
    stats["validation"] = dev
    stats["WidePool"] = extra
    seen = {d for rels in training.values() for d in rels}
    overlap = set(claims[: len(training)]) & set(claims[len(training) :])
    stats.update(
        archive_sha256=SHA256,
        documents=len(docs),
        identical_texts=len(overlap),
        excluded_train_ids=excluded,
        train_queries=len(training),
        test_queries=len(test),
    )
    rows = []
    for i, qid in enumerate(sorted(test), len(training)):
        scores = predict(model, features[i])
        ranked = pools[i][np.argsort(-scores, kind="stable")]
        wide = pools[i][np.argsort(-predict(broad, expanded[i]), kind="stable")]
        rows.append(
            {
                "id": qid,
                "text": claims[i] if include_text else "",
                "grades": test[qid],
                "slice": "seen" if seen.intersection(test[qid]) else "unseen",
                "runs": {
                    name: [docs[d] for d in order]
                    for name, order in (
                        ("BM25", first[i]),
                        ("RRF", pools[i]),
                        ("RankNet", ranked),
                        ("WidePool", wide),
                    )
                },
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    save(
        output / "study.json",
        {
            "version": 1,
            "name": "BEIR · SciFact",
            "evidence": "measured",
            "queries": rows,
        },
    )
    save(output / "training.json", stats)
    save(output / "weights.json", [x.tolist() for x in model])
    save(output / "wide-weights.json", [x.tolist() for x in broad])
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--include-text", action="store_true", help="include source queries in private reports"
    )
    args = parser.parse_args()
    run(args.archive, args.output, include_text=args.include_text)
