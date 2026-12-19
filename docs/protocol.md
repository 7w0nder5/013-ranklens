# Original SciFact experiment design

This protocol describes the first model. The later WidePool experiment was exploratory and is documented separately in [results](results.md).

Before metric analysis, the initial fit revealed exact text overlap despite disjoint IDs. Exclude training claims with verbatim test text (871 and 1291), then refit from scratch. Keep all test queries. Use the filtered training judgments for the seen/unseen split. This does not rule out paraphrases.

Use the original [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) archive. Keep all 300 test queries including first-stage misses. Use only training labels for optimization. The primary comparison is BM25 against a pairwise neural reranker at depth 10. Report reciprocal rank fusion as a secondary diagnostic. No test-based model selection.

Retrieve 50 documents per channel from the same 5,183 documents using body plus title BM25, title BM25, word bigram TF-IDF and character TF-IDF. Use equal-weight RRF (constant 60) to select 50 for reranking. Use channel scores relative to each query peak and reciprocal ranks. No document or query IDs as model features. Train on all retrieved train positives paired against the first 12 unjudged documents in this pool per query. Missing judgments can create false negatives.

Use 16 tanh units with a linear head and pairwise logistic loss. Run full-batch Adam for 120 updates at 0.015 with seed 13. Report nDCG, recall, MRR and hit rate at ten. Show slices for queries with and without a relevant article in the training judgments. Inspect duplicated claim text across splits separately. All measurements describe this fixed corpus, with no inference about answer accuracy.
