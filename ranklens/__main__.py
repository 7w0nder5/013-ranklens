"""Evaluate, fuse, import and review ranked retrieval results."""

import argparse
import sys
from collections.abc import Iterable
from itertools import chain
from pathlib import Path

from . import __version__, compare, fuse, read_study, rerank
from .analysis import hit_curve
from .consensus import consensus
from .contract import MAX_BYTES, check_reference, parse, read_bytes
from .evidence import additional_queries
from .judgments import apply_reviews, study_queue
from .output import dashboard, encode, hit_changes, publish, publish_many, report_json
from .schema import Queue, Study
from .trec import load_trec


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="ranklens", description=__doc__, allow_abbrev=False)
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="command", required=True)

    def command(name: str, description: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=description, description=description, allow_abbrev=False)
        if name != "trec":
            p.add_argument("study", type=Path)
        if name in ("compare", "queue", "rerank", "consensus", "curve"):
            p.add_argument("baseline")
            p.add_argument("challenger")
            p.add_argument("-k", type=int, default=10)
        if name not in ("compare", "curve"):
            p.add_argument("-o", "--output", required=True, type=Path, help="new JSON path")
        return p

    curve = command("curve", "Count lost and gained known hits at every depth from 1 through k.")
    curve.add_argument(
        "--bounds", action="store_true", help="include exact extrema over missing hit labels"
    )
    check = command("compare", "Compare two runs and optionally enforce release budgets.")
    check.add_argument("--html", type=Path, help="new offline dashboard path")
    check.add_argument(
        "--reference", type=Path, help="pin query population, labels and baseline to another study"
    )
    check.add_argument("--json", type=Path, help="new report JSON path")
    check.add_argument(
        "--hit-changes", type=Path, help="write lost and gained query IDs without query text"
    )
    check.add_argument("--margin", type=float, help="enable gate, max mean nDCG loss in [0,1]")
    check.add_argument("--max-lost-rate", type=float, help="hit-loss budget (default 0.05)")
    check.add_argument("--min-queries", type=int, help="required queries per group (default 30)")
    check.add_argument("--require-judged", action="store_true", help="require full top-k judgments")
    window = command(
        "rerank", "Reorder the baseline top-k by another run without changing membership."
    )
    window.add_argument("name")
    fusion = command("fuse", "Add an equal-weight reciprocal rank fusion run.")
    fusion.add_argument("name")
    fusion.add_argument("sources", nargs="+")
    fusion.add_argument("--constant", type=int, default=60)
    fusion.add_argument("--depth", type=int, default=100)
    trec = command("trec", "Import a qrels file and two or more TREC runs.")
    trec.add_argument("qrels", type=Path)
    trec.add_argument("runs", nargs="+", type=Path)
    trec.add_argument("--name", required=True)
    trec.add_argument("--evidence", choices=["measured", "synthetic"], required=True)
    queue = command("queue", "Prioritize unjudged documents for human review.")
    queue.add_argument("--limit", type=int, default=100)
    double = command(
        "consensus", "Require two complete, agreeing reviews for the entire unjudged top-k pool."
    )
    double.add_argument("first", type=Path)
    double.add_argument("second", type=Path)
    double.add_argument("--max-grade", type=int, required=True)
    apply = command("apply", "Merge a filled review queue into a new study.")
    apply.add_argument("reviews", type=Path)
    return cli


def evaluate(study: Study, args: argparse.Namespace) -> int:
    paths = [path for path in (args.html, args.json, args.hit_changes) if path]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("report paths must be distinct")
    for path in paths:
        if path.exists() or path.is_symlink() or not path.parent.is_dir():
            raise ValueError(f"expected a new file in an existing directory: {path}")
    if args.reference:
        check_reference(study, read_study(args.reference), args.baseline)
    if args.margin is None and (
        args.max_lost_rate is not None or args.min_queries is not None or args.require_judged
    ):
        raise ValueError("gate options require an explicit --margin")
    report = compare(
        study,
        args.baseline,
        args.challenger,
        k=args.k,
        margin=args.margin,
        max_lost_rate=0.05 if args.max_lost_rate is None else args.max_lost_rate,
        min_queries=30 if args.min_queries is None else args.min_queries,
        require_judged=args.require_judged,
    )
    outputs: list[tuple[Path, Iterable[str]]] = []
    if args.html:
        outputs.append((args.html, dashboard(report)))
    if args.json:
        outputs.append((args.json, chain(report_json(report), ["\n"])))
    if args.hit_changes:
        outputs.append((args.hit_changes, [encode(hit_changes(report)), "\n"]))
    publish_many(outputs)
    stats = report["summary"]
    gate = report["gate"]
    print(f"{stats['n']} queries | k={args.k} | {report['evidence']} | gate={gate['status']}")
    print("metric      baseline   challenger       delta")
    for key in stats["base"]:
        print(
            f"{key:8}  {stats['base'][key]:10.6f}  {stats['trial'][key]:11.6f}"
            f"  {stats['delta'][key]:+10.6f}"
        )
    low, high = stats["ci"]
    print(f"95% paired nDCG interval [{low:+.6f}, {high:+.6f}]")
    print(f"lost hits {stats['lost_hits']}/{stats['n']} | upper 95% {stats['lost_upper']:.4%}")
    print(f"unjudged pairs {stats['unjudged']} | binary bounds {stats['judgment_range']}")
    if gate["status"] != "disabled":
        for label, group in [("overall", stats), *report["slices"].items()]:
            count = additional_queries(
                group["n"], group["lost_hits"], gate["max_lost_rate"], gate["min_queries"]
            )
            if count != 0:
                print(
                    f"  {ascii(label)}: additional queries for lost-hit bound only, assuming no new losses: "
                    f"{count if count is not None else 'beyond study limit'}"
                )
    for reason in gate["reasons"]:
        print("  " + ascii(reason)[1:-1])
    return {"disabled": 0, "pass": 0, "fail": 1, "inconclusive": 2}[gate["status"]]


def run(args: argparse.Namespace) -> int:
    result: Study | Queue
    if args.command == "trec":
        result = load_trec(args.qrels, args.runs, name=args.name, evidence=args.evidence)
    else:
        study = read_study(args.study)
        if args.command == "curve":
            rows = hit_curve(study, args.baseline, args.challenger, k=args.k, bounds=args.bounds)
            print(encode(rows))
            return 0
        if args.command == "compare":
            return evaluate(study, args)
        if args.command == "fuse":
            result = fuse(study, args.name, args.sources, constant=args.constant, depth=args.depth)
        elif args.command == "rerank":
            result = rerank(study, args.name, args.baseline, args.challenger, k=args.k)
        elif args.command == "consensus":
            if args.first.samefile(args.second):
                raise ValueError("two distinct review files required")
            result = consensus(
                study,
                args.baseline,
                args.challenger,
                parse(read_bytes(args.first)),
                parse(read_bytes(args.second)),
                k=args.k,
                max_grade=args.max_grade,
            )
        elif args.command == "queue":
            result = study_queue(study, args.baseline, args.challenger, args.k, args.limit)
        else:
            result = apply_reviews(study, parse(read_bytes(args.reviews)))
    data = encode(result) + "\n"
    if len(data.encode("utf-8")) > MAX_BYTES:
        raise ValueError("generated JSON exceeds 32 MiB")
    publish(args.output, data)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as exc:
        print("ranklens: " + ascii(str(exc))[1:-1], file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
