# Archive reconstruction · 1.2

**The original full-judgment gates remain inconclusive on both datasets.** There are no new independent reviews. This experiment measures membership in the released citation lists and reachability in a specific crawl. A missing edge tells us nothing conclusive about semantic relevance. See the [aggregate manifest](census-v1.2.json) and the [unchanged review protocol](evidence.md).

## Decisions for the finite relation task

The original rankings, k = 10, query IDs, slices and reference labels are pinned. Both systems are compared with BM25 using the existing full-coverage check. The nDCG margin is 0.02 and the maximum lost-hit rate is 5%. Each group needs 30 queries. We use the same two-sided 95% paired bootstrap with 4,000 draws and seed 13 and the same one-sided 95% exact binomial bound. A run that exceeds a bound cannot pass. Each complete comparison has zero unmeasured relations within the top-ten union. All 6,970 original pending pairs were included in the census even when Window retrieves a smaller union.

| Dataset | System | Relation nDCG change | Lowest group CI endpoint | Highest group loss bound | Archive check | Original full judgments |
| --- | --- | ---: | ---: | ---: | --- | --- |
| SciFact, 300 | Window | +.00838 | −.01328 | 2.84% | pass | inconclusive |
| SciFact, 300 | WidePool | +.03115 | −.00023 | 5.93% | inconclusive | inconclusive |
| NFCorpus, 323 | Window | +.00236 | −.00128 | 0.92% | pass | inconclusive |
| NFCorpus, 323 | WidePool | +.01310 | +.00267 | 4.03% | pass | inconclusive |

Window was introduced in 1.1 and preserves the BM25 top-ten membership. It cannot recover hits outside that set. WidePool still loses a baseline hit on 2 of 104 original unseen SciFact queries. In the [previously defined](evidence.md) additional cohort of 275, its upper bound is 6.48%. The separate pooled experiment on 575 queries meets the archive thresholds at 4.54% for the unseen slice. Pooling does not fix either individual cohort.

## What was measured

**SciFact** uses the [authors' definition of cited documents](https://github.com/allenai/scifact/blob/master/doc/data.md). The forward pass reads each published citation set. The reverse pass indexes the validation members of the five cross-validation partitions. Every split reproduces the train plus development population of 1,109 claims, with each ID held out exactly once. These are copies from the same source. They check consistency and provide no independent relevance votes. A repeated reference is counted once, resulting in 339 unique edges from 340 occurrences. The 300 × 5,183 matrix contains no listed citation among the 3,798 pending pairs. Exactly 193 claims have a unique verbatim match in the [additional contexts](https://github.com/allenai/scifact/blob/master/doc/claims-with-citances.md). Those contexts are supplementary and never assign a grade.

**NFCorpus** uses the [authors' direct and one-hop definitions](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/). For each of 323 fixed queries we traverse the outgoing URLs in the archived dump and measure all 3,633 targets. We separately index all direct links across source splits in reverse. This verifies all 5,355 direct URL edges. Only label reconstruction reads those splits. No target data is used to tune ranks. URLs and IDs are compared exactly and shared page URLs retain all outgoing edges.

The 1,173,459 cells contain 576 direct and 12,301 one-hop relations. All 12,334 published positive grades are preserved. In 543 cases the four-level file marks a marginal relation despite an archived one-hop path. The archive measurement records that path and retains the conflict. Of these, 16 lie in the original pool. The remaining 3,156 pending pairs have no observed path. We leave every original review item untouched.

## Robustness to conflicting sources and missing pages

For each query, let each disputed edge independently take value 0 or 1. At a fixed number of active edges, the ideal DCG depends on their count alone. Assigning them in ascending order of signed rank discount minimizes the numerator. Include off-list edges with weight zero since they can affect the denominator. Scanning all counts gives the minimum ratio. A lost hit is possible exactly when no fixed trial positive exists and the baseline has a fixed positive or a disputed baseline-only edge.

Every paired resample mean and its order statistics are monotone in each query delta for fixed bootstrap indices. Evaluating the componentwise minimum vector gives the worst lower endpoint. The exact binomial upper bound is monotone in lost hits. The two worst values may arise from different assignments. Satisfying both budgets guarantees the limits for every assignment in the specified set. The calculation neither supplies votes nor estimates how likely any assignment is.

| Variable edges | System | Worst lower endpoint | Most lost | Upper bound | Within budgets throughout |
| --- | --- | ---: | ---: | ---: | --- |
| 543 disputes | Window | −.00142 | 0 | 0.92% | yes |
| 543 disputes | WidePool | +.00215 | 7 | 4.03% | yes |
| 115,966 including missing pages | Window | −.00476 | 0 | 0.92% | yes |
| 115,966 including missing pages | WidePool | −.02155 | 13 | 6.32% | no |

The second stress test lets any absent medical target become an indirect link for each of 33 queries referencing 35 distinct unresolved HTTP URLs. It also retains all 543 disputes. Allowing independent assignments even for shared URLs is conservative. This says nothing about unknown changes to direct links or the quality of a semantic relevance judgment.

## Measurement contract

The [replication manifest](replication-v1.2.json) separates the original decisions from the relation checks. It records the generator commit, runtime, source URLs, member digests and outputs reproduced byte for byte with Python hash seeds 1 and 2. Download timestamps were not retained. The checksums identify the source bytes. The raw numerical report preserves the existing compare API field names so verification can compare the objects directly. In its archive projections, `require_judged` enforces complete relation scope and `unjudged` counts unmeasured relations. Only the separately recorded original decisions describe review coverage.

## Reproduction

Complete [the 1.1 reproduction](evidence.md) first. Keep all pinned archives, including the SciFact-Open metadata prefix, in the working directory. Use the recorded Python 3.14.2 environment for byte comparisons. With the original audit at `runs/audit`, use fresh output paths.

```sh
curl -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/claims_with_citances.jsonl -o claims_with_citances.jsonl
python -m experiments.census . runs/audit runs/census
python -m checks.census runs/census runs/audit docs/census-v1.2.json
python -m experiments.brief runs/census/census.json runs/census/index.html
```

The aggregate includes input and projection fingerprints, sorted domain and index hashes, row-major matrix digests and exact conflict and witness hashes. The checker replays all 6,970 witnesses and both gate types. It exhausts all 41,716 assignments across 25 real queries with one to fifteen conflicts for each system. Larger cases use the sorted scan. A mismatch stops verification. The numerical manifest is specific to this experiment and runtime.

Local ledgers include all positive edges, all existing grades and explicit measurements for both top tens. Their separate `archived_relation` contract prevents direct import as a study or a review queue. The comparison adapter exists only in memory. The manifest retains the original decisions separately and never authorizes a release on their behalf. Keep raw inputs, ledgers and witnesses private. Respect the source terms including NFCorpus academic-use conditions.
