"""Strict, rank-authoritative subset of TREC text files."""

import re
from collections.abc import Iterator, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Literal

from .contract import MAX_RANK, identifier, read_bytes, validate
from .schema import Query, Study


def _lines(path: str | Path, length: int) -> Iterator[tuple[str, list[str]]]:
    for line_no, line in enumerate(read_bytes(path).decode("utf-8").splitlines(), 1):
        values = line.split()
        where = f"{path}:{line_no}"
        if len(values) != length:
            raise ValueError(f"{where}: expected {length} columns")
        yield where, values


def load_trec(
    qrels: str | Path,
    runs: Sequence[str | Path],
    *,
    name: str,
    evidence: Literal["measured", "synthetic"],
) -> Study:
    """One run tag per file. Reject missing queries and contradictory score order."""
    if not 2 <= len(runs) <= 32:
        raise ValueError("provide 2..32 run files")
    queries: dict[str, Query] = {}
    for where, (qid, iteration, doc, grade) in _lines(qrels, 4):
        if iteration != "0" or grade not in ("0", "1", "2", "3", "4"):
            raise ValueError(f"{where}: expected qid 0 doc grade (0..4)")
        row = queries.setdefault(
            qid,
            {
                "id": qid,
                "text": "",
                "slice": "all",
                "grades": {},
                "runs": {},
            },
        )
        if doc in row["grades"]:
            raise ValueError(f"{where}: duplicate judgment")
        row["grades"][doc] = int(grade)
    tags = set()
    for path in runs:
        tag = None
        results: dict[str, dict[int, tuple[Decimal, str]]] = {}
        for where, (qid, marker, doc, rank, score, system) in _lines(path, 6):
            if tag is None:
                tag = identifier(system, where)
            if marker != "Q0" or system != tag or qid not in queries:
                raise ValueError(f"{where}: expected Q0, one run tag and a judged query")
            if not re.fullmatch(r"[1-9][0-9]{0,3}", rank) or int(rank) > MAX_RANK:
                raise ValueError(f"{where}: invalid rank")
            if len(score) > 64 or not re.fullmatch(
                r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?", score
            ):
                raise ValueError(f"{where}: invalid score")
            items = results.setdefault(qid, {})
            if int(rank) in items:
                raise ValueError(f"{where}: duplicate rank")
            items[int(rank)] = (Decimal(score), doc)
        if not tag or tag in tags or results.keys() != queries.keys():
            raise ValueError(f"{path}: empty file, repeated tag or missing query")
        tags.add(tag)
        for qid, items in results.items():
            if len(items) != max(items):
                raise ValueError(f"{path}: non-contiguous ranks for {qid!r}")
            order = [items[i + 1] for i in range(len(items))]
            if any(a[0] < b[0] for a, b in zip(order, order[1:], strict=False)):
                raise ValueError(f"{path}: scores increase with rank for {qid!r}")
            queries[qid]["runs"][tag] = [doc for _, doc in order]
    study: Study = {
        "version": 1,
        "name": name,
        "evidence": evidence,
        "queries": list(queries.values()),
    }
    validate(study)
    return study
