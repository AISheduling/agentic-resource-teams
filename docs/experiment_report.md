# Experiment report

## Scope and provenance

The extraction benchmark consists of 120 development fragments and the original
40-fragment control set. The six source PDFs, coordinate snapshots, gold records,
saved model answers and predictions are retained. The source archive is preserved
separately (SHA-256: `c87cf9dfbbd5b2be24bf5f51a14ccd8f410d23f16022d23d5f477bcaf3a430d0`). A separate exploratory split was attempted during
development; it is not part of this benchmark and remains available in the source
archive. The original control set has been inspected during development and must
not be represented as a fresh independent holdout. No failed or partial predictions
were changed to completed predictions.

The two `data/prepared/*.jsonl` benchmark files are byte-identical to their
respective original annotations. The frozen split digests are also enforced by the
runner. The stored protocols and per-method journals in `results/` retain historical
serialized identifiers because modifying them would invalidate provenance and
prompt hashes. They are not legacy runnable script versions.

## Extraction results

All 120/40 records have saved predictions; some are partial. These micro F1 values
are computed with the original evaluator, using all saved predictions including
partial outcomes. The evaluator was not tuned on the results of this refactoring.

| Dataset | Method | Completed | Basic F1 | Strict F1 |
|---|---|---:|---:|---:|
| DEV120 | B3 | 120/120 | 0.551020 | 0.387755 |
| DEV120 | B0 | 116/120 | 0.461305 | 0.270106 |
| DEV120 | B1 | 115/120 | 0.441860 | 0.264535 |
| DEV120 | B2 | 113/120 | 0.551622 | 0.351032 |
| TEST40 | B3 | 40/40 | 0.560606 | 0.560606 |
| TEST40 | B0 | 39/40 | 0.408759 | 0.364964 |
| TEST40 | B1 | 39/40 | 0.411348 | 0.354610 |
| TEST40 | B2 | 38/40 | 0.492958 | 0.408451 |

On the common completed subset (111 DEV and 37 TEST fragments), the comparison is:

| Dataset | Method | Basic F1 | Strict F1 |
|---|---|---:|---:|
| DEV120 | B3 | 0.528517 | 0.384030 |
| DEV120 | B0 | 0.438031 | 0.258065 |
| DEV120 | B1 | 0.421394 | 0.246353 |
| DEV120 | B2 | 0.539735 | 0.327815 |
| TEST40 | B3 | 0.587302 | 0.587302 |
| TEST40 | B0 | 0.412214 | 0.366412 |
| TEST40 | B1 | 0.414815 | 0.355556 |
| TEST40 | B2 | 0.500000 | 0.411765 |

B2 improves over B0 and B1 on both splits, but does not outperform B3 on
Strict F1. The original TEST B1 archive has 39 completed fragments, a later
snapshot than the earlier 33/40 status output. The JSON reports include coverage,
missing and partial IDs, per-source scores, and the common-completed comparison.
Original B3 MLflow run IDs: DEV `a2d7c41714884f0ebcea0fad78e5f2f3`,
TEST `718b512eb372445f908e0d8b3a2b4b3d`. The original commit and protocol metadata
are stored alongside the predictions. No B0–B2 run IDs are invented for incomplete
runs.

## Retrieval

BM25, vector and RRF diagnostic records are retained in `results/retrieval/`,
including the contextual DEV diagnostic. Their relevance judgments and scope are
different from the extraction splits and must be reported separately. Vector and
hybrid retrieval require the configured embedding model. This refactoring did not
rerun the embedding-based experiments.

## Reproducibility

- Locked dependency installation succeeded on Linux with Python 3.12.
- Frozen split, source coordinates, norm codes and six PDF checks passed.
- Recalculated all eight Basic/Strict metric pairs exactly.
- Replayed B3 on all 160 fragments: extracted relation lists exactly matched.
- Replayed all 460 previously completed B0/B1/B2 records with saved model
  replies and prompt-hash validation: relations exactly matched. The replay
  runs under PYTHONHASHSEED=0, forbids network dispatch, and copies SQLite state.
- A fresh local B3 TEST40 run through the consolidated CLI reproduced F1.
- The mocked extraction/journal-resume tests do not dispatch API requests.
- A real new Selectel model run was not performed. Cached replay proves local
  processing equivalence, not deterministic provider outputs or API availability.

## Remaining engineering debt

The public entry points are consolidated; the private engine retains installed
processing stages to preserve the order of transformations and exact prompt
contracts. The final package is not yet a complete architectural rewrite.
Version-shaped fields inside source/prompt contracts and archived metadata are
intentional compatibility identifiers. Historical scripts, patch archives,
unrelated prior experiments and obsolete executable entry points are excluded.
The test groups cover the carried-forward behavioral contracts, not every
historical version-specific test module. The initial data-preparation command
validates the frozen prepared corpus; it does not regenerate the full PDF/OCR
layout from scratch.

The engineering cleanup resolved all 130 Ruff violations, including loop-variable
binding warnings. Ruff lint and formatting both pass. Type annotations and
explicit call, collection, and runtime contracts eliminated all 1911 original
Mypy diagnostics (354 remained after the initial cleanup). The default Mypy
target now checks 110 source files across `src`, `scripts`, and `tests` with
strict mode unchanged and no additional suppression. The `make check` target
passes. The JSON exchange boundary and dynamically installed engine hooks retain
their explicit dynamic types; passing Mypy is not a proof of total runtime type
safety. The checker does not verify the internals of untyped third-party packages.

The full suite has 96 passing tests and one strict expected failure: the norm
work-title word order differs. The coordinate and quantity assertions are
separately tested and pass. The title test explicitly selects the final norm parser,
and its result no longer depends on whether another test assembled the engine.
The defect has not been silently deleted, and the
historical gold and evaluator have not been edited to hide it. All 22 archived
result/journal/state files in the two benchmark directories are byte-identical
to the original source archive, and all eight original F1 pairs and prediction
replay tests pass after the cleanup. No fresh paid model dispatch was performed.
The original work archive remains unchanged. A fresh Windows and provider-connected
run is recommended before claiming full end-to-end reproducibility.
