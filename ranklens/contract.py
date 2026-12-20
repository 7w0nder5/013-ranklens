"""One strict contract shared by JSON, adapters, and the public Python API."""

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any, NoReturn

from .schema import Study

MAX_BYTES = 32 * 1024 * 1024
MAX_QUERIES = 10_000
MAX_RANK = 1_000


def fingerprint(study: Study) -> str:
    raw = json.dumps(study, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_bytes(path: str | Path) -> bytes:
    with Path(path).open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds 32 MiB")
    return raw


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member {key[:80]!r}")
        result[key] = value
    return result


def _invalid(value: str) -> NoReturn:
    raise ValueError(f"invalid number {value}")


def _depth(obj: object, level: int = 0) -> None:
    if level > 12:
        raise ValueError("excessive JSON nesting")
    if isinstance(obj, (dict, list)):
        for child in obj.values() if isinstance(obj, dict) else obj:
            _depth(child, level + 1)


def parse(raw: bytes) -> Any:
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds 32 MiB")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_invalid)
        _depth(obj)
        return obj
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc


def read_study(path: str | Path) -> Study:
    study: Study = parse(read_bytes(path))
    validate(study)
    return study


def check_reference(study: Study, reference: Study, baseline: str) -> None:
    """Pin the population and baseline while allowing other named runs to change."""
    if baseline not in validate(reference) or baseline not in validate(study):
        raise ValueError("reference baseline must exist in both studies")
    if study["name"] != reference["name"] or study["evidence"] != reference["evidence"]:
        raise ValueError("reference study name or evidence changed")
    known = {q["id"]: q for q in reference["queries"]}
    if known.keys() != {q["id"] for q in study["queries"]}:
        raise ValueError("reference query population changed")
    for query in study["queries"]:
        expected = known[query["id"]]
        if (
            query["text"] != expected["text"]
            or query["slice"] != expected["slice"]
            or query["grades"] != expected["grades"]
            or query["runs"][baseline] != expected["runs"][baseline]
        ):
            raise ValueError(f"reference mismatch for query {query['id']!r}")


def identifier(value: object, where: str) -> str:
    if (
        type(value) is not str
        or not 1 <= len(value) <= 160
        or value.strip() != value
        or any(unicodedata.category(c) in ("Cc", "Cf", "Cs", "Zl", "Zp") for c in value)
    ):
        raise ValueError(f"{where}: expected a printable ID, 1..160 characters")
    return value


def integer(value: object, lo: int, hi: int, where: str) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{where}: expected integer in [{lo}, {hi}]")
    return value


def _keys(obj: object, keys: set[str], where: str) -> None:
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError(f"{where}: expected exactly {', '.join(sorted(keys))}")


def validate(study: Study) -> set[str]:
    _keys(study, {"version", "name", "evidence", "queries"}, "study")
    integer(study["version"], 1, 1, "version")
    identifier(study["name"], "name")
    if study["evidence"] not in ("synthetic", "measured"):
        raise ValueError("evidence: expected synthetic or measured")
    queries = study["queries"]
    if type(queries) is not list or not 1 <= len(queries) <= MAX_QUERIES:
        raise ValueError(f"queries: expected 1..{MAX_QUERIES} rows")
    seen, groups = set(), set()
    systems = None
    for i, row in enumerate(queries):
        path = f"queries[{i}]"
        _keys(row, {"id", "text", "slice", "grades", "runs"}, path)
        qid = identifier(row["id"], path + ".id")
        if qid in seen:
            raise ValueError(f"{path}: duplicate query {qid!r}")
        seen.add(qid)
        groups.add(identifier(row["slice"], path + ".slice"))
        if len(groups) > 100:
            raise ValueError("at most 100 slices")
        text = row["text"]
        if type(text) is not str or len(text) > 4096:
            raise ValueError(f"{path}.text: expected string up to 4096 characters")
        text.encode("utf-8")
        grades = row["grades"]
        if type(grades) is not dict or not 1 <= len(grades) <= 50_000:
            raise ValueError(f"{path}.grades: expected 1..50000 judgments")
        for doc, grade in grades.items():
            identifier(doc, path + ".grades")
            integer(grade, 0, 4, path + ".grades")
        if max(grades.values()) == 0:
            raise ValueError(f"{path}: at least one positive judgment required")
        runs = row["runs"]
        if type(runs) is not dict or not 2 <= len(runs) <= 32:
            raise ValueError(f"{path}.runs: expected 2..32 systems")
        if systems is None:
            systems = set(runs)
        if systems != runs.keys():
            raise ValueError(f"{path}: missing or unexpected system; use [] for a known empty run")
        for name, ranking in runs.items():
            identifier(name, path + ".runs")
            if type(ranking) is not list or len(ranking) > MAX_RANK:
                raise ValueError(f"{path}.runs: expected at most {MAX_RANK} ranked documents")
            for doc in ranking:
                identifier(doc, path + ".runs")
            if len(set(ranking)) != len(ranking):
                raise ValueError(f"{path}: repeated document in {name!r}")
    assert systems is not None
    return systems


def validate_pair(study: Study, baseline: str, challenger: str, k: int) -> None:
    systems = validate(study)
    identifier(baseline, "baseline")
    identifier(challenger, "challenger")
    if baseline == challenger or {baseline, challenger} - systems:
        raise ValueError("choose two distinct systems present in every query")
    integer(k, 1, MAX_RANK, "k")
