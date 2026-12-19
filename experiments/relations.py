"""Finite source-relation census. No fallback from a missing relevance judgment."""

import hashlib
from collections import Counter, defaultdict

from ranklens.output import encode


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def census(universe, forward, reverse, sources, known, pool, *, citation=False):
    """Verify both projections of every edge, then measure only the frozen domain."""
    check(universe and universe == reverse.keys(), "incomplete reverse domain")
    check(forward.keys() == sources.keys() == known.keys() == pool.keys(), "query domain changed")
    docs = sorted(universe)
    digest = hashlib.sha256(encode(docs).encode())
    counts = Counter()
    rows = {}
    for qid in sorted(forward):
        origin, adjacent = sources[qid]
        check(origin and adjacent is not None, "missing source")
        direct, indirect = forward[qid]
        check(direct | indirect <= universe, "unknown target")
        check(pool[qid] | known[qid].keys() <= universe, "out-of-domain ID")
        vector = bytearray()
        for d in docs:
            parents = reverse[d]
            if citation:
                left = int(d in direct)
                right = int(origin in parents)
            else:
                check(parents, "unverified target")
                left = 2 if d in direct else 1 if d in indirect else 0
                right = 2 if origin in parents else int(not parents.isdisjoint(adjacent))
            check(left == right, "source projections disagree")
            vector.append(left)
        counts.update(vector)
        digest.update(encode([qid, len(vector)]).encode())
        digest.update(vector)
        grades = {
            d: g
            for d, g in zip(docs, vector, strict=True)
            if g or d in pool[qid] or d in known[qid]
        }
        check(all(grades[d] == v for d, v in known[qid].items()), "known grade would change")
        rows[qid] = grades
    return rows, {
        "queries": len(forward),
        "documents": len(docs),
        "pairs": sum(counts.values()),
        "query_ids_sha256": hashlib.sha256(encode(sorted(forward)).encode()).hexdigest(),
        "document_ids_sha256": hashlib.sha256(encode(docs).encode()).hexdigest(),
        "forward_sha256": hashlib.sha256(
            encode(
                [[i, sorted(forward[i][0]), sorted(forward[i][1])] for i in sorted(forward)]
            ).encode()
        ).hexdigest(),
        "reverse_sha256": hashlib.sha256(
            encode([[d, sorted(reverse[d])] for d in docs]).encode()
        ).hexdigest(),
        "histogram": {str(k): counts[k] for k in sorted(counts)},
        "matrix_sha256": digest.hexdigest(),
    }


def citations(claims, folds, universe, known, pool):
    """A source citation has weight one. Use the complete fold partitions as a cross-check."""
    check(len(folds) == 5, "expected five folds")
    validation = {}
    for train, dev in folds:
        check(not train.keys() & dev.keys() and train | dev == claims, "invalid fold partition")
        check(not validation.keys() & dev.keys(), "duplicate validation claim")
        validation.update(dev)
    check(validation == claims, "missing validation claim")
    forward, sources = {}, {}
    # All corpus IDs are vertices, including papers cited only outside this split.
    inverted = {d: set() for d in universe}
    for qid, record in validation.items():
        for doc in record["cited_doc_ids"]:
            check(str(doc) in universe, "citation outside source corpus")
            inverted[str(doc)].add(qid)
    for i in known:
        ids = claims[i]["cited_doc_ids"]
        check(ids and all(type(x) is int for x in ids), "invalid citation list")
        # The source can cite a paper more than once. Preserve occurrences
        # in the witness file while measuring the binary relation once.
        forward[i] = {str(d) for d in ids}, set()
        sources[i] = i, set()
    rows, info = census(universe, forward, inverted, sources, known, pool, citation=True)
    info["repeated_citation_occurrences"] = sum(
        len(claims[i]["cited_doc_ids"]) - len(forward[i][0]) for i in known
    )
    return rows, info


def links(docs, pages, official_direct, universe, known, pool):
    """Compare forward URL traversal with reverse joins on author-assigned direct edges."""
    target = {docs[d]: d for d in universe}
    check(len(target) == len(universe), "ambiguous target URL")
    outgoing = defaultdict(set)
    for page in pages.values():
        outgoing[page[1]].update(target[u] for u in page[12].split(",") if u in target)
    check(
        {(url, d) for url, ids in outgoing.items() for d in ids} == official_direct,
        "direct source graph disagrees with official links",
    )
    reverse = defaultdict(set)
    for url, doc in official_direct:
        reverse[doc].add(url)
    forward, sources, unresolved = {}, {}, {}
    for i in known:
        page = pages[i]
        adjacent = {x for field in page[8:12] for x in field.split(",") if x}
        unresolved[i] = sorted(adjacent - outgoing.keys())
        direct = {target[u] for u in page[12].split(",") if u in target}
        via = {d for u in adjacent if u in outgoing for d in outgoing[u]}
        forward[i] = direct, via
        sources[i] = page[1], adjacent
    rows, info = census(universe, forward, reverse, sources, known, pool)
    info["direct_url_edges"] = len(official_direct)
    info["unresolved_http_urls"] = len(
        {u for urls in unresolved.values() for u in urls if u.startswith(("http://", "https://"))}
    )
    info["queries_with_unresolved_http_urls"] = sum(
        any(u.startswith(("http://", "https://")) for u in urls) for urls in unresolved.values()
    )
    return rows, info, reverse, sources, unresolved
