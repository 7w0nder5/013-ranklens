# Method and assumptions

## Metrics at k

Fix k from 1 to 1,000 before inspecting results. Every query has equal weight. DCG is the sum of `(2^grade - 1) / log2(rank + 1)` at one-based ranks through k. The ideal denominator is computed from all grades in descending order through k. This exponential gain convention can differ from linear-gain leaderboard numbers. Recall counts distinct retrieved positives divided by all judged positives. Reciprocal rank uses the first positive, and hit is one if any positive appeared. No match scores zero on all four metrics. MRR averages reciprocal ranks. Positive means grade above zero. Unjudged documents count as zero in these point estimates.

For each query subtract baseline nDCG from challenger nDCG. Positive, zero and negative differences count as wins, ties and losses. The reported delta is the mean paired difference. A **lost hit** requires a positive baseline hit and zero challenger hits. Its rate uses all queries as the denominator, including baseline misses. Newly gained hits never cancel this count.

## Uncertainty and decisions

For the mean delta, resample paired differences with replacement 4,000 times. Draw n values per sample from the ID-ordered rows using Python Random with seed 13. Use nearest-rank percentiles 2.5 and 97.5. Identical observations produce a point interval. The interval is approximate and can underestimate uncertainty with few events.

For x lost hits in n queries, invert the binomial CDF at 0.05 for the one-sided 95% Clopper–Pearson upper bound. With no losses this gives `1 - 0.05^(1/n)`. At n = 58 that is still over 5%. At x = n the upper bound is one. The implementation uses a descending probability recurrence with a bracketed search. [SciPy reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

Run the same checks for the entire set and each nonduplicated slice. Enabling a gate requires an explicit nDCG margin. Defaults are 30 queries per group and a 5% loss budget. Both budgets accept 0–1 inclusive. The minimum sample setting accepts 30–10,000.

- Synthetic studies cannot pass. An undersized group is inconclusive. So is a group where both systems miss every query.
- An eligible group's observed mean loss or observed lost-hit rate above its budget fails the gate. This is a policy decision, without a claim of statistical significance.
- Otherwise the paired lower bound must be at least minus the margin, and the binomial upper bound must be at most the loss budget. An unmet bound yields insufficient evidence. With `--require-judged`, incomplete top-k labels also block approval.
- An observed failure takes precedence over unresolved checks. Only fully passing groups produce a pass.

Intervals are pointwise. They assume independent representative queries and fixed systems. Correlated sessions, repeated paraphrases, tuning on the evaluation set and noisy judgments weaken these interpretations. The tool offers no joint coverage guarantee across groups or repeated releases. For clustered traffic, construct an independent sample upstream. Check absolute quality separately. A relative gate alone cannot establish that either system is useful.

## Missing judgments

### How many lost hits survive every completion?

Run `python -m ranklens curve examples/demo.json keyword hybrid --bounds`. The known-hit columns stay unchanged. At each cutoff, the minimum lost count includes a query only when the baseline has a known positive and the challenger has neither a known positive nor an unjudged document. The maximum needs the challenger to have no known positive. The baseline must then have a known positive or an unjudged document absent from the challenger prefix. One document receives the same label in both runs. Swap the runs to bound gains.

Each missing document can contribute from its first rank in one list until it appears in the other or that other list hits. Merge these intervals in rank order and update difference arrays. The extra scan is linear in the number of examined ranks plus the number of cutoffs. It does not enumerate completions. The extrema are pointwise across depths and directions. A single assignment need not attain all of them together. These deterministic counts have no sampling confidence attached and never change a gate.

### nDCG sensitivity

For each unjudged document in either top-k list, define its weight as the challenger discount minus the baseline discount. A missing rank contributes zero. Let D be the known DCG difference. If exactly m unknown documents become grade 1, the new numerator is D plus the sum of their weights. The ideal denominator depends only on m because all new positives have the same grade. They append after the known positives until rank k.

For fixed m the smallest m weights minimize the numerator and the largest m maximize it. Sort once and scan both ends over all m, including zero. This gives both extrema in O(k log k) time after computing the known ideal. Per-query choices are independent, so averaging extrema gives the macro bounds. Tests compare the algorithm to exhaustive assignments. These are sensitivity bounds over binary labels on the observed pool, not probability intervals. Higher missing grades and additional relevant documents outside the pool are excluded.

The review queue sorts by absolute discount difference divided by the known ideal. Query ID and document ID break ties. This heuristic prioritizes direct impact on the numerator. It does not model uncertainty in the denominator or provide an unbiased sample for evaluation.

## Fusion

The CLI combines any two or more distinct runs by adding `1 / (constant + rank)` for each appearance. Missing documents contribute zero. The default constant is 60. Rational arithmetic preserves ties, resolved by ascending document ID. The output depth defaults to 100. See [Cormack, Clarke and Büttcher, SIGIR 2009](https://doi.org/10.1145/1571941.1572114).
