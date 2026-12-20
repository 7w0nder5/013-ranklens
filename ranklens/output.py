"""Portable offline reports and exclusive output creation."""

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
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


def report_json(report: Report) -> Iterator[str]:
    """Keep field order and numeric encoding identical to encode(report)."""
    yield "{"
    for index, (name, value) in enumerate(report.items()):
        if index:
            yield ","
        yield encode(name) + ":"
        if name != "rows":
            yield encode(value)
            continue
        yield "["
        rows = report["rows"]
        for i in range(0, len(rows), 32):
            if i:
                yield ","
            yield encode(rows[i : i + 32])[1:-1]
        yield "]"
    yield "}"


def dashboard(report: Report) -> Iterator[str]:
    template = files("ranklens").joinpath("dashboard.html").read_text(encoding="utf-8")
    marker = "__RANKLENS_DATA__"
    if template.count(marker) != 1:
        raise ValueError("invalid dashboard template")
    start, end = template.split(marker)
    yield start
    for part in report_json(report):
        yield part.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    yield end


def html(report: Report) -> str:
    return "".join(dashboard(report))


def publish_many(outputs: Iterable[tuple[Path, Iterable[str]]]) -> None:
    """Stage complete files before linking, and report partial publication."""
    staged = []
    with ExitStack() as cleanup:
        for path, parts in outputs:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                cleanup.callback(tmp.unlink, missing_ok=True)
                for part in parts:
                    f.write(part.encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            staged.append((tmp, path))
        # A final path can be replaced between a stat and an unlink. Only
        # clean up private staging names, never a published destination.
        published: list[str] = []
        for tmp, path in staged:
            try:
                os.link(tmp, path)
            except OSError as exc:
                if not published:
                    raise
                raise OSError(
                    f"could not publish {path}: {exc}. "
                    f"Published before failure: {encode(published)}"
                ) from exc
            published.append(str(path))


def publish(path: Path, content: str) -> None:
    publish_many([(Path(path), [content])])
