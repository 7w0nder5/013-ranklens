# Input and output contract

## Study v1

The input is a UTF-8 JSON object. [Complete synthetic example](../examples/demo.json). Each record below has exactly the listed keys. Names and identifiers are compared verbatim. No normalization, trimming, alias resolution or case folding occurs.

| Record | Required fields |
| --- | --- |
| Study | `version` integer 1, `name` identifier, `evidence` either `synthetic` or `measured`, `queries` array of 1–10,000 Query objects |
| Query | `id` unique identifier, `text` string up to 4,096 characters (empty allowed), `slice` one identifier, `grades` map from document ID to integer 0–4, `runs` map from system ID to ordered list of document IDs |

Identifiers contain 1–160 Unicode code points with no leading or trailing whitespace, control characters, format controls, surrogates, line or paragraph separators. A study allows up to 100 slices. All queries must have the same 2–32 systems. Each list has at most 1,000 distinct IDs, with the best match first. Empty lists are explicit retrieval misses. Missing logs must be investigated before export.

Supply 1–50,000 judgments per query and at least one grade above zero. Include known relevant documents even if neither system retrieved them. Grade zero means judged irrelevant. Omission means unknown. Judgments must be comparable across systems. Input files are limited to 32 MiB each. Duplicate members, nonfinite constants, excessive nesting, boolean grades, invalid UTF-8 and unknown keys fail validation.

The program cannot detect fabricated evidence or queries absent from every run without a trusted reference. `--reference` checks study name, evidence, query IDs, text, slices, grades and full baseline rankings against an existing valid study. Input row order may change. Other runs may change. Keep that reference under separate review.

## TREC subset

The adapter accepts whitespace-delimited UTF-8 text with no header or blank lines. The qrels file has four columns `query-id 0 document-id grade`. Each run file has six columns `query-id Q0 document-id rank score tag`. See [qrels](../examples/qrels.txt) and [one run](../examples/a.run).

Use one distinct tag per run file. Supply every judged query exactly once per ranking, with one row per result. Ranks are unique, contiguous positive integers from 1, with no leading zeros. Scores are finite decimal values in nonincreasing order by rank. Explicit ranks resolve score ties. Scores may use scientific notation with up to four exponent digits and 64 characters overall. Files may be interleaved by query. Missing or extra queries, repeated judgments, mixed tags and inconsistent scores are errors. Use JSON for empty rankings. Standard tools that sort by score and break ties differently may disagree.

## Reports and reviews

The report contains `version`, `name`, `evidence`, `sha256`, `k`, `baseline`, `challenger`, `gate`, `summary`, `slices` and `rows`. Field types are in [schema.py](../ranklens/schema.py). Rankings are truncated to k in the report. Query rows are ordered by ID. The embedded data in the offline HTML and the JSON output describe the same comparison.

The SHA-256 fingerprint covers the full study serialized with Python JSON, sorted object keys, compact separators, UTF-8 and literal Unicode. Array order matters. It detects stale reviews and does not authenticate a source. Review queues contain this fingerprint plus `items` with exact `query`, `document` and `grade` fields. A filled grade must be an integer 0–4. Each imported document must occur in a run for its query. Existing grades, unknown IDs and duplicate reviews are rejected.

Each output file is staged on its destination filesystem, flushed and linked exclusively. A multi-file command preflights both paths but provides per-file atomicity only. Check the process exit status and use a fresh output directory per run. On failure, never consume files left from earlier invocations.
