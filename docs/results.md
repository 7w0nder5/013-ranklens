# Two retrieval experiments

## What changed

The [original SciFact design](protocol.md) performed poorly. A small [RankNet-style model](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/) demoted enough useful documents to lose 48 baseline hits. RRF had at least one known positive in its top 50 for 272 queries, compared with 262 for BM25. The neural reranker still returned a hit in only 209 top tens. This is a useful regression case for a retrieval gate.

A second, exploratory model named **WidePool** used more negatives and stronger rank features. It was designed after seeing the first result. Its SciFact figures should be treated as exploratory. We then held its weights fixed and transferred to [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) without using target training or development judgments. The target corpus supplies the document-frequency statistics for its own index. The target test split supplies query IDs and evaluation judgments.

## Measured test results

All metrics use depth 10. The [complete aggregate JSON](metrics.json) contains full precision, per-group evidence, decisions and label bounds. The implementation uses exponential gain for graded labels and a local BM25 tokenizer. Do not compare these numbers directly to published leaderboards with other conventions.

| Collection | Run | nDCG | Recall | MRR | Hit rate | Lost vs BM25 | Example gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SciFact | BM25 | .6602 | .7843 | .6258 | .8033 | — | reference |
| SciFact | RRF | .5591 | .7438 | .5069 | .7633 | 20 | fail |
| SciFact | RankNet | .5297 | .6772 | .4891 | .6967 | 48 | fail |
| SciFact | WidePool | .6914 | .8406 | .6491 | .8533 | 6 | inconclusive |
| NFCorpus | BM25 | .3058 | .1432 | .5163 | .6718 | — | reference |
| NFCorpus | RRF | .3064 | .1513 | .5052 | .6997 | 9 | pass |
| NFCorpus | WidePool | .3188 | .1526 | .5209 | .6966 | 7 | pass |

The example policy allows 0.02 nDCG loss and a 5% lost-hit rate with at least 30 queries per group. It scores unknowns as zero. It illustrates policy behavior and is not a production recommendation.

- On SciFact, WidePool improved 56 queries, tied 206 and worsened 38. The nDCG change was +0.03115 with paired 95% interval [+0.01351, +0.04924]. Of 196 queries with at least one relevant document in the training judgments, four lost all hits. Of 104 without such overlap, two lost all hits. That second group's one-sided upper bound is **5.93%**, above budget, even though the aggregate bound is 3.91%.
- On NFCorpus, the same weights gave +0.01299 with interval [+0.00258, +0.02459]. The upper bound for seven losses among 323 queries is 4.03%. RRF had slightly higher hit rate than WidePool. There is no universal winner across objectives.
- The top-ten unions have 3,798 and 3,203 unjudged query–document pairs respectively. Binary completion can reverse both mean deltas. With `--require-judged` neither WidePool comparison passes. No claim is made about generation quality, domain safety, unseen languages or latency.

## Training record

The [SciFact archive](https://huggingface.co/datasets/BeIR/scifact) has 5,183 documents, 809 training queries and 300 test queries. Training and test IDs are disjoint, but training IDs 871 and 1291 repeat test texts verbatim. Both were excluded and the models refit before scoring. Of 807 remaining training queries, 730 provided valid pairs.

Each query uses title plus body BM25 (k1 1.2, b 0.75, binary query terms), title BM25, sublinear TF-IDF word bigrams and character four-grams within word boundaries. TF-IDF requires document frequency at least two. Use scikit-learn defaults otherwise. Each channel contributes up to 50 positive scores. This vectorized experiment sums floating-point reciprocal contributions with offset 60, then selects up to 50 results. Document IDs in ascending order resolve equal machine scores. The standalone fusion CLI uses exact rational arithmetic and can differ at numerical ties.

Both networks use 16 hidden tanh units, a linear output and mean pairwise softplus loss with full-batch Adam. The first model uses four query-relative scores and four scaled RRF contributions. It pairs each positive with up to 12 highest-ranked unjudged documents, producing 9,828 pairs. WidePool adds reciprocal ranks and their square roots, plus every fourth negative after the first twelve. This produced 17,868 pairs. Unjudged negatives may include relevant items. Both changes were made together, so this experiment cannot isolate their individual effects.

Within training, split by the first SHA-256 byte of the exact UTF-8 query text (below 51 for validation). On 148 held-out training queries, BM25 scored .6220 nDCG, RankNet .4887 and WidePool .6587. Refit on the filtered training set. Two local runs produced identical weights and ranked document IDs. The WidePool JSON weight file SHA-256 was `7a7cb12f5d65354de5ecb29164ffe8e96526513fa5377c846c85cc0972844b90`. Floating point and library differences can affect other environments.

## Reproduce

We used Python 3.14.2 on Windows x64. Install [experiment packages](../experiments/requirements.txt) in a separate environment. Download the original BEIR archives [scifact.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) and [nfcorpus.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip). Check the [BEIR dataset listing](https://github.com/beir-cellar/beir/wiki/Datasets-available) and source terms before use. The scripts verify archive SHA-256 before reading members in memory. They never extract arbitrary paths.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.scifact scifact.zip runs/scifact
python -m experiments.transfer nfcorpus.zip runs/scifact/wide-weights.json runs/transfer.json
python -m experiments.results runs/scifact/study.json runs/transfer.json runs/metrics.json
python -m ranklens compare runs/scifact/study.json BM25 WidePool --html runs/scifact.html
python -m ranklens compare runs/transfer.json BM25 WidePool --margin 0.02 --html runs/transfer.html
```

Use new paths on each run. Append `--include-text` to either experiment to include the original queries in private studies. The default omits text. Both modes retain document IDs and labels locally. Public output here is limited to aggregates. To exercise the blocking paths, run the following separately. Expect exit 1 and exit 2 respectively.

```sh
python -m ranklens compare runs/scifact/study.json BM25 RankNet --margin 0.02
python -m ranklens compare runs/scifact/study.json BM25 WidePool --margin 0.02
```

The optional experiments materialize dense query-by-document score arrays for these two small collections. They are research fixtures. The standard-library evaluation engine only needs ranked IDs.
