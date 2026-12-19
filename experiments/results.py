"""Collect aggregate results for the two fixed BEIR evaluations."""

import argparse
import json
from pathlib import Path

from ranklens import compare, read_study
from ranklens.output import publish


def results(scifact, transfer):
    studies = {
        "SciFact": (scifact, 300, ("RRF", "RankNet", "WidePool")),
        "NFCorpus": (transfer, 323, ("RRF", "WidePool")),
    }
    results = {}
    for name, (path, n, systems) in studies.items():
        data = read_study(path)
        if data["name"] != f"BEIR · {name}" or len(data["queries"]) != n:
            raise ValueError("unexpected study name or population")
        results[name] = {}
        for system in systems:
            report = compare(data, "BM25", system, k=10, margin=0.02, max_lost_rate=0.05)
            results[name][system] = {key: report[key] for key in ("gate", "summary", "slices")}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scifact", type=Path)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    aggregate = results(args.scifact, args.transfer)
    publish(args.output, json.dumps(aggregate, indent=2, allow_nan=False) + "\n")
