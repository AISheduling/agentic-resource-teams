# Source hierarchy and alternatives — cumulative patch

This patch includes the preceding source-consistency patch and supersedes it.
No annotations, source PDFs, evaluator, ADR, archived predictions or B3 are
changed. The archive is root-relative. No additional dependency or paid API
request is required for verification.

## Changes

- Six source-local cards are indexed in LABOR_7353 by literal PDF-page title
  offsets. A roster does not cross a card boundary. K-1/K-2 are worker IDs,
  not grades or multiplicities. Both grades and roster counts are retained
  as source metadata; scalar grade/count are assigned only to individually
  identified workers or an unambiguous physical performer cell.
- Work hierarchy: card title, technique heading, named step, micro-operation.
  Independently timed graph/table rows remain independent. Auxiliary steps
  retain source details and parent links; named steps are not collapsed
  merely because they occur during masonry. A verified TTK 5.x subsection
  continues across pages until a new 5.x subsection.
- Generic masonry labels can inherit a verified heading. Specific actions
  retain their own objects; table operation names come from their physical
  cells. Inverted temporary strengthening sentences are nominalized only if
  the work object and resource are both supported by the source.
- Earlier source fixes carry forward physical row structure, split headers,
  cross-page continuations and ditto chains. No numeric value is inherited
  from an adjacent row. Labor graph duration and person-minutes are separate.
- Whole-expression condition equivalents are normalized without dropping
  polarity, thresholds, units or intervals. Generic continuous quality
  monitoring remains provenance; explicit intervals remain conditions.
- Binary alternatives are inferred only for exactly two separately evidenced
  resources in one clause with a literal OR and no AND/compound expression.
  Existing Boolean expression indices and norm/variant choices are preserved.
  Ambiguous existing groups are flagged, not automatically deleted.
- Recovery coalesces same-source-row duplicates with compatible values only;
  conflicts in material grade, technical characteristics, counts, quantities,
  norm components, variants and distinct table rows remain separate.
- Prompt context is passed per source span, including prose, with source
  heading/roster provenance. B3 uses the old unmodified pipeline.

## Offline diagnostic, not model rerun

The current cached DEV120 B2 coverage is 113 completed + 7 partial, full 120
denominator. Current TEST40 is the archived original 40 (20 GESN, 20 outer
card); B2 coverage 38 completed + 2 partial. These do not constitute a new
independent test. The changed prompts and upstream model extraction have not
been assessed by live API calls. ADR +5 strict improvement and overall target
73/56 are not guaranteed.

| DEV120 method | Old source patch Basic | Now Basic | Old source patch Strict | Now Strict |
|---|---:|---:|---:|---:|
| B3 | 55.10% | 55.10% | 38.78% | 38.78% |
| B0 | 49.92% | 55.73% | 40.31% | 41.49% |
| B1 | 50.77% | 54.71% | 40.87% | 42.04% |
| B2 | 61.65% | 63.25% | 50.23% | 51.20% |

LABOR B2 Basic grows 61.06→64.00%, Strict declines 60.18→53.33%; source
identity enrichment and changes to operation labels can differ from older
gold encoding. No gold/evaluator edits were made to hide this. Inner card
B2 grows 43.93/26.59→46.24/34.68%; TTK 73.68/57.14→73.68/60.15%.
TEST40 B2 49.65/41.13→49.65/45.39%. Unclassified source cells and compound
alternatives remain limitations. The result is a diagnostic on development
and previously seen output, not a basis for choosing a new test sample.

## Verification and installation

15 targeted tests pass (source consistency plus operation hierarchy);
Ruff and mypy on changed modules pass; split preflight checks pass offline.
From the root after extracting the archive:

    uv run --no-sync python -m pytest -q tests/test_source_consistency.py tests/test_operation_hierarchy.py
    uv run --no-sync python scripts/run_experiment.py --dataset DEV120 --check
    uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --check
    uv run --no-sync python scripts/replay_source_consistency.py --out results/operation_hierarchy_replay.json

The replay output path must not already exist. For a fresh paid run use a new
run name and explicitly approved cutoff and transfer. Do not resume a run
with a different protocol hash. The archive contains no results files in
results/, no API keys, and no new gold.
