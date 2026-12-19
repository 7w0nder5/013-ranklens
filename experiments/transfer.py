"""Apply the fixed SciFact network to NFCorpus without fitting to target judgments."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .network import predict
from .scifact import augment, dataset, retrieve, save


@threadpool_limits.wrap(limits=1)
def transfer(archive, weights, output, include_text):
    corpus, queries, _, test = dataset(archive, "nfcorpus")
    model = [np.array(x, dtype=float) for x in json.loads(weights.read_bytes())]
    if [m.shape for m in model] != [(16, 16), (16,), (16,)] or not all(
        np.isfinite(x).all() for x in model
    ):
        raise ValueError("expected finite WidePool parameters")
    ids = sorted(test)
    docs = sorted(corpus)
    titles = [corpus[d]["title"] for d in docs]
    texts = [corpus[d]["title"] + " " + corpus[d]["text"] for d in docs]
    queries = [queries[q]["text"] for q in ids]
    first, pools, features = retrieve(titles, texts, queries)
    rows = []
    for i, x in enumerate(augment(features)):
        scores = predict(model, x)
        if not np.isfinite(scores).all():
            raise ArithmeticError("non-finite prediction")
        order = pools[i][np.argsort(-scores, kind="stable")]
        rows.append(
            {
                "id": ids[i],
                "text": queries[i] if include_text else "",
                "slice": "all",
                "grades": test[ids[i]],
                "runs": {
                    "BM25": [docs[d] for d in first[i]],
                    "RRF": [docs[d] for d in pools[i]],
                    "WidePool": [docs[d] for d in order],
                },
            }
        )
    save(output, {"name": "BEIR · NFCorpus", "version": 1, "evidence": "measured", "queries": rows})
    print(f"{len(rows)} queries, {len(docs)} documents")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-text", action="store_true")
    args = parser.parse_args()
    transfer(args.archive, args.weights, args.output, args.include_text)
