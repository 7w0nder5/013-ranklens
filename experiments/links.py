"""Trace unjudged pairs to archived source relations without guessing relevance."""

from collections import Counter, defaultdict


def link_graph(source):
    def rows(name, width):
        for line in source.extractfile("nfcorpus/raw/" + name):
            fields = line.decode().rstrip("\r\n").split("\t")
            if len(fields) != width:
                raise ValueError("unexpected NFCorpus raw schema")
            yield fields

    docs = {row[0]: row[1] for row in rows("doc_dump.txt", 4)}
    pages = {row[0]: row for row in rows("nfdump.txt", 13)}
    if len(docs) != 5371 or len(pages) != 3437:
        raise ValueError("incomplete NFCorpus crawl")
    outgoing = defaultdict(set)
    for page in pages.values():
        outgoing[page[1]].update(page[12].split(","))
    return docs, pages, outgoing


def trace_nf(study, source, extended):
    docs, pages, outgoing = link_graph(source)
    found = []
    counts = Counter()
    for row in study["queries"]:
        page = pages[row["id"]]
        direct = set(page[12].split(","))
        via = defaultdict(set)
        # Raw schema: article, question, topic and video links at offsets 8..11.
        # Several pages share a URL. Keep the union of their outgoing edges.
        for field in page[8:12]:
            for url in field.split(","):
                for target in outgoing.get(url, ()):
                    via[target].add(url)
        for doc, grade in row["grades"].items():
            url = docs[doc]
            actual = 2 if url in direct else 1 if url in via else 0
            if actual != grade:
                raise ValueError("could not reproduce an existing NFCorpus link")
        pool = set(row["runs"]["BM25"][:10]) | set(row["runs"]["WidePool"][:10])
        for doc in sorted(pool - row["grades"].keys()):
            url = docs[doc]
            if url in direct or url in via:
                status = "source-discrepancy"
            elif extended.get((row["id"], doc)) == 1:
                status = "explicit-marginal"
            else:
                status = "no-archived-path"
            counts[status] += 1
            found.append(
                {
                    "query": row["id"],
                    "document": doc,
                    "status": status,
                    "page": page[1],
                    "target": url,
                    "via": sorted(via.get(url, ())),
                }
            )
    return dict(counts), found


def trace_scifact(study, claims):
    audit = []
    for row in study["queries"]:
        cited = [str(doc) for doc in claims[row["id"]]["cited_doc_ids"]]
        if set(cited) != row["grades"].keys():
            raise ValueError("citation set differs")
        pool = set(row["runs"]["BM25"][:10]) | set(row["runs"]["WidePool"][:10])
        for doc in sorted(pool - row["grades"].keys()):
            audit.append(
                {
                    "query": row["id"],
                    "document": doc,
                    "status": "outside-citation-list",
                    "cited_doc_ids": cited,
                }
            )
    return audit
