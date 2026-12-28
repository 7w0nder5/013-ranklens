# Evidence audit · 1.1

**The original SciFact decision remains inconclusive.** The extended sample passes the original statistical checks, but the separate cohorts do not both pass for WidePool. Every comparison remains blocked under full-judgment mode. [Aggregate results](evidence-v1.1.json) include both decisions. The v1.0 [results](results.md) are unchanged.

## Same policy, different evidence

All comparisons use BM25, depth 10, a 0.02 nDCG loss margin, at least 30 queries per group, the 95% paired interval, and the 5% lost-hit budget with a one-sided 95% exact binomial bound. The implementation of the gate and its statistics is unchanged. Gains cannot offset a lost hit. We run each comparison twice, once with the original point-scoring convention and once requiring complete labels.

| SciFact cohort | Queries | BM25 nDCG | WidePool nDCG | Lost hits in unseen | Upper bound | Standard gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Original | 300 | .6602 | .6914 | 2/104 | 5.93% | inconclusive |
| Additional | 275 | .6880 | .7062 | 2/95 | 6.48% | inconclusive |
| Combined | 575 | .6735 | .6984 | 4/199 | 4.54% | pass |

The original group would need 20 more observations with no additional losses to meet this bound alone. This arithmetic is a planning aid. We used the whole eligible additional cohort in a single evaluation, including both new losses. We did not stop when a running threshold was crossed. The combined unseen mean nDCG change was +0.01962 with paired interval [+0.00099, +0.03849].

The additional claims come from the original [SciFact test split](https://github.com/allenai/scifact) with citation IDs from [SciFact-Open](https://github.com/dwadden/scifact-open). All 809 train and 300 development citation sets reproduce the corresponding BEIR positive sets exactly. We evaluate citation retrieval on the same 5,183 documents. We do not turn support or contradiction decisions into retrieval grades. The supplementary study is distinct from the official SciFact-Open task.

The metadata covers 279 of the 300 original test claims. In ascending numerical ID order, discard exact texts present in training, development or earlier retained claims. This leaves 275 disjoint IDs and texts. Missing metadata, paraphrases and claims from shared sources can affect representativeness and independence. The pooled result is supplementary evidence. No official benchmark split is replaced. The experiment verifies the frozen WidePool weights by SHA-256 before scoring and uses the same filtered training citations to define seen and unseen.

## A second ranking policy

`Window` sorts the BM25 top ten according to their positions in the full WidePool ranking. Missing IDs follow in original order. Everything below rank ten remains unchanged. This rule never reads relevance labels. It preserves hit rate and recall at the selected depth under **any** assignment of grades. It cannot recover a hit from outside that window. nDCG and MRR can still fall, and the ordinary statistical checks still apply.

| Cohort | Window nDCG | Change vs BM25 | Paired 95% interval | Standard gate | Full labels |
| --- | ---: | ---: | --- | --- | --- |
| Original | .6686 | +.0084 | [−.0036, +.0208] | pass | inconclusive |
| Additional | .7009 | +.0129 | [+.0015, +.0245] | pass | inconclusive |
| Combined | .6840 | +.0106 | [+.0025, +.0190] | pass | inconclusive |
| NFCorpus | .3081 | +.0023 | [−.0013, +.0062] | pass | inconclusive |

Window was designed after observing the original evaluation and before scoring the new claims. On the original group it had no missed hits among 104 unseen queries, for an upper bound of 2.84%. The interval for its mean change on the full original cohort includes zero. This is evidence for the relative budget, not proof of superiority. Its smaller unjudged union is a consequence of restricted retrieval. We still review the full BM25 and WidePool union.

## What could actually be labeled

A review unit is one query and document pair in the two top-ten lists. The following checks are deliberately separate from point scoring.

| Source | Initial unknowns | Verified additions | Remaining |
| --- | ---: | ---: | ---: |
| SciFact | 3,798 | 0 | 3,798 |
| NFCorpus | 3,203 | 31 | 3,172 |

**SciFact.** All 3,798 pairs are outside the original citation lists. That establishes absence from a list, without a separate human verdict on relevance. No new grade was inferred. The additional claims do not label the existing queries. The two lost-hit queries in the original unseen group remain in scope on both sides.

**NFCorpus.** We checked all 12,334 BEIR positive grades against the authors' three-level file, the four-level file and the archived raw link graph. We joined exact IDs and URLs, retaining all outgoing edges for shared page URLs. Direct medical links and one internal hop reproduced all known positive grades. The [authors' dataset](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) and [paper](https://www.cl.uni-heidelberg.de/~riezler/publications/papers/ECIR2016.pdf) distinguish marginal links, which carry grade 1 on the four-level scale and 0 in the original three-level experiment.

Of 47 explicitly marginal pairs in the pool, 16 also had an indirect path in the archived crawl. Those conflicting pairs remain unjudged and are listed locally in `discrepancies.json`. Only the remaining 31 received source-backed grade 0 in a separate copy. No point score changed. The other 3,156 pairs without an archived path stay unknown. Neither absence from qrels nor model predictions create a label.

The binary sensitivity range is insufficient for NFCorpus. For the remaining unjudged pairs, allowing grades 0, 1 or 2 gives a WidePool mean nDCG delta between −0.2516 and +0.4418. For SciFact, binary completion gives −0.4171 to +0.4726. Both can reverse the observed direction. These are attainable extrema on the fixed pool up to floating-point precision.

### Computing graded bounds

Each grade g contributes layers of size 1, 2, …, 2^(g−1) with successive doubling. For any fixed histogram of missing grades, assign the highest grades to the largest signed differences in rank discount. By pairwise exchange this maximizes the numerator for that histogram. The ideal denominator depends only on grade counts. At layer j the number of new positives m must be no larger than at layer j−1. A suffix maximum over the previous layer enforces this nesting.

For a feasible ratio r, the dynamic program finds the completion maximizing F(r) = N − rD and retains both N and D. Its ratio N/D gives the next feasible value. The known ideal DCG is positive and bounds every completed denominator from below, so the best ratio is at most r + F(r) / known_ideal. Stop when the remaining bracket is at most 10⁻¹³ wide. After twelve updates, switch to 48 bisections if needed. Reverse signs for the lower endpoint. Binary grades use the simpler sorted scan. [Tests](../tests/test_evidence.py) compare both endpoints against exhaustive assignments including off-list positives, partial lists and tied ranks.

## Reproduce with verified archives

First run the [v1.0 experiments](results.md) in their default text-free mode with the recorded Python and library versions. Use a new output directory. Keep the BEIR archives in the working directory and download these three additional sources there.

```sh
curl -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o scifact-original.tar.gz
curl -fL --range 0-131071 https://scifact.s3.us-west-2.amazonaws.com/scifact-open/latest/scifact_open.tar.gz -o scifact-prefix.gz
curl -fL https://www.cl.uni-heidelberg.de/downloads/statnlp/nfcorpus.tar.gz -o nfcorpus.tar.gz
python -m experiments.holdout . runs/scifact/wide-weights.json runs/holdout.json
python -m experiments.audit . runs/scifact/study.json runs/transfer.json runs/holdout.json runs/audit
python -m checks.review_browser runs/audit --channel msedge
```

Use `curl.exe` on Windows. The prefix contains the complete 105,777-byte citation metadata member, which is verified separately by digest. The large document collection is unused. A full archive with the same member also works. The recorded audit rejects differences in the three serialized study fingerprints and the fitted weights. Cross-platform numerical differences may therefore require a separate study. Do not bypass the check to claim replication. No raw study, text, review packet or learned weights are distributed. Observe the original data terms, including NFCorpus's academic-use conditions.

## Complete double review

Open `scifact-review.html` or `nfcorpus-review.html` locally in two independent review sessions. The packets contain source text and citation or link traces, with system identities and ranks hidden. Order depends only on the pair IDs. Save progress before closing. Skip unresolved cases. A private progress export may contain a subset. For final import require both complete files and adjudicate disagreements against the original source.

```sh
python -m ranklens consensus runs/audit/SciFact-study.json BM25 WidePool first.json second.json --max-grade 1 -o reviewed.json
python -m ranklens compare reviewed.json BM25 WidePool --margin 0.02 --max-lost-rate 0.05 --min-queries 30 --require-judged
```

For NFCorpus use `NFCorpus-source-study.json` and `--max-grade 2`. The consensus command checks both fingerprints, exact pool coverage, grades and agreement before emitting a new file. Two distinct files cannot prove reviewer identity or independence. Keep a separate review log. Never treat progress exports as approval. The original single-review `apply` command remains available for exploratory work.
