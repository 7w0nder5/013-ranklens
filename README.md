# RankLens · 013

**Did the new retriever improve search while quietly breaking queries that used to work?** RankLens compares two rankings on the same queries. It measures lost hits, checks each slice separately, and shows which missing relevance judgments could change the conclusion.

[简体中文](README.zh-CN.md) · [Data contract](docs/contract.md) · [Statistical method](docs/method.md) · [Measured results](docs/results.md) · [Download](https://github.com/7w0nder5/013-ranklens/releases/latest)

![RankLens dashboard with aggregate metrics, query groups and uncertainty intervals](docs/dashboard.png)

## Find the regressions behind a flat hit rate

Both demo runs hit 10 of 12 queries at depth 10. From the repository root, use Python 3.11 or later and choose new output paths.

~~~sh
python -m ranklens compare examples/demo.json keyword hybrid --hit-changes changes.json --html demo.html
~~~

In changes.json, CS-04 and OPS-03 lost their last known hit. OPS-04 and SDK-03 gained one. Expand OPS-03 in the dashboard to see why the three unjudged results need review. The compact file includes query IDs, slices and counts of distinct unjudged documents in the top-k union. It omits query text and document lists. Check IDs and slice names before sharing.

[Demo input](examples/demo.json) · [Paired analysis](ranklens/analysis.py) · [Archival evidence](docs/census.md) · [Relation tests](tests/test_relations.py)

## 1.2 · Reproducing 6,970 archival relations

[The new experiment](docs/census.md) checks 2,728,359 claim–paper and page–document pairs in both directions. It preserves all 543 NFCorpus conflicts and tests the effect of 35 missing pages. Window meets the statistical thresholds for archived relations on both datasets. WidePool misses the SciFact loss bound and cannot guarantee the NFCorpus limits under the missing-page stress test.

**Both original full-judgment gates remain inconclusive.** No human votes were generated. [Aggregate results](docs/census-v1.2.json) separate source measurements from the original decisions.

## 1.1 · Evidence audit

[Read the evidence audit](docs/evidence.md) for 275 additional SciFact queries, the archived link audit, graded sensitivity bounds and independent double review. The original WidePool cohort remains inconclusive. The combined sample meets the statistical budget. Both benchmarks still lack complete labels.

To keep the same top-k documents and only change their order, use a second system as a preference list. This preserves recall and hit rate at k. Ranking quality still has to pass the same checks.

```sh
python -m ranklens rerank examples/demo.json keyword hybrid Window -k 3 -o window.json
python -m ranklens compare window.json keyword Window -k 3 --reference examples/demo.json
```

## Try it locally

From the checkout, use Python 3.11 or newer. The core needs no third-party packages, service, GPU, credentials or network connection.

```sh
python -m ranklens compare examples/demo.json keyword hybrid --html demo.html --json report.json
```

Open `demo.html` and select **EN**, then **Lost hits only**. The synthetic example has a higher mean nDCG and unchanged hit rate. Two queries lost all hits, offset by two newly solved queries. Expand a row to inspect document ranks and grades. The report is a standalone HTML file with all data inside. Share it only with people allowed to read those queries and judgments.

The release also contains a ready-to-open synthetic report, a Python wheel and a single-file CLI. Run `python ranklens.pyz --help` or install the wheel to use `ranklens` directly. Output paths must be new files in existing directories on a filesystem supporting hard links.

Large comparisons write the HTML and JSON in batches of 32 queries. When requesting multiple reports, wait for the command to finish before reading them. RankLens finishes all temporary files before publishing any of them. A late collision or crash can leave a partial set. If a link fails, the error lists the paths already published. Check those files before retrying with new names. RankLens never removes a published path because another writer could have replaced it.

## Evaluate a change

Use this for knowledge-base retrieval, embedding migrations, hybrid search, index rebuilds, reranking, or changing a RAG chunking policy with stable document IDs. If chunks change, map both rankings to the same judged unit and deduplicate before evaluation.

1. Freeze your evaluation set, relevance grades, baseline, slices and release limits. Use an independent query sample. Keep a trusted copy of the reference study.
2. Export ordered IDs from each system into the [study format](docs/contract.md) or import the supported TREC subset.
3. Compare the new runs to the frozen reference. Review regressions and label gaps before making a decision.

```sh
python -m ranklens trec examples/qrels.txt examples/a.run examples/b.run --name example --evidence synthetic -o imported.json
python -m ranklens fuse imported.json combined old new -o fused.json
python -m ranklens compare fused.json old combined --reference imported.json -k 3
```

For a measured study, supply release limits explicitly. The values below are examples. Pick them before examining results.

```sh
python -m ranklens compare current.json old new --reference frozen.json -k 10 --margin 0.02 --max-lost-rate 0.05 --min-queries 50 --require-judged --json decision.json
```

| Exit | Meaning |
| --- | --- |
| 0 | Passed every enabled check, or successfully generated a report without a gate |
| 1 | An eligible group exceeded an observed budget |
| 2 | Insufficient evidence, synthetic gate, invalid input or I/O error |

**Only a command with `--margin` enables a release gate.** Exit 2 must block deployment. Reports are still emitted for valid failing or inconclusive comparisons. Budgets apply overall and to every slice. `--require-judged` blocks approval when any document in the top-k union lacks a grade. Without it, unjudged IDs receive zero gain and the report quantifies sensitivity to missing labels.

## Review missing judgments

```sh
python -m ranklens queue examples/demo.json keyword hybrid --limit 8 -o reviews.json
```

Show the reviewer the underlying queries and documents by ID. Assign each `grade` an integer from 0 to 4 on the original rubric. Remove any unresolved items from the queue before importing. The queue omits system names and ranks. Its order prioritizes rank disagreement.

```sh
python -m ranklens apply examples/demo.json reviews.json -o relabeled.json
python -m ranklens compare relabeled.json keyword hybrid
```

The import checks the source fingerprint, rejects overwrites and produces a new study. A labeling change requires a reviewed update to the reference for future gates.

## Python API

```python
from ranklens import compare, read_study

report = compare(read_study("examples/demo.json"), "keyword", "hybrid", k=10)
for row in report["rows"]:
    if row["base"]["hit"] and not row["trial"]["hit"]:
        print(row["id"], row["before"], row["after"])
```

## Reproduction

On SciFact, a small pairwise neural network lost 48 previously successful queries. A revised model cut that to six, yet one group still had too little evidence for the example budget. On NFCorpus the same frozen weights improved nDCG@10 by 0.0130. [Reproduce both experiments](docs/results.md) including the failed model and the independent numerical checks.

Run `python -m unittest discover -s tests -v` for the standard-library suite. The [release checklist](docs/verification.md) covers browser behavior, packaging, numerical checks and CI.

[MIT license](LICENSE) for this code. Research datasets are separate downloads subject to their own terms.


---

[Project index](https://github.com/7w0nder5)　·　[CI runs](https://github.com/7w0nder5/013-ranklens/actions)
