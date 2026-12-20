"""Portable offline reports and exclusive output creation."""

import json
import os
import tempfile
from importlib.resources import files
from pathlib import Path

from .schema import Report


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def hit_changes(report: Report) -> dict[str, object]:
    """Collect only queries that gained or lost their last known hit at k."""
    lost, gained = [], []
    for row in report["rows"]:
        before = row["base"]["hit"]
        if before == row["trial"]["hit"]:
            continue
        group = lost if before else gained
        group.append({"id": row["id"], "slice": row["slice"], "unjudged": row["unjudged"]})
    return {
        "sha256": report["sha256"],
        "evidence": report["evidence"],
        "baseline": report["baseline"],
        "challenger": report["challenger"],
        "k": report["k"],
        "n": report["summary"]["n"],
        "lost": lost,
        "gained": gained,
    }


def html(report: Report) -> str:
    template = files("ranklens").joinpath("dashboard.html").read_text(encoding="utf-8")
    marker = "__RANKLENS_DATA__"
    if template.count(marker) != 1:
        raise ValueError("invalid dashboard template")
    safe = encode(report).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return template.replace(marker, safe)


def publish(path: Path, content: str) -> None:
    """Stage a complete file, then create the final link without overwriting."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
