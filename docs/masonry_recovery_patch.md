# Masonry recovery v3 — cumulative source patch

The archive supersedes both earlier source-consistency and operation-hierarchy
patches. It is root-relative and includes all prior changes. No gold, ADR,
PDF, evaluator or archived result is changed. No API requests were made.

## Source changes
- In work-map graphs, card-scoped roster grades and numbers are retained as
  provenance. A code is not a literal grade or operation participant count.
  Graph rows remain independent with separate duration and person-minutes.
- Card-level characteristics are applied only to actual parent work, not
  independent steps. Preparation and technique details retain source hierarchy.
- Verified physical operation cells with explicit material destination and
  strongly asserted bricklaying clauses recover missing material edges.
  No recovery based on a bare figure caption, safety/strength explanation,
  text defining a method, unsupported number, or unrelated table cell.
- Work names inherit actual source headings; a coordinated transport action
  preserves cargo and destination instead of dropping them.
- Explicit local singular grades and counts, article counts and installation
  interval/clearances are extracted without confusing figure labels with count.
- An explicit complete winter-method list is recovered as one OR group, with
  distinct branches, grade limits and source conditions. Existing or incomplete
  choices are not overwritten. Source-supported duplicates remain separated
  by physical row, variant and incompatible attributes.
- Source context audit: ten DEV120 LABOR_7353 fragments have a supplied
  heading from page 5 even though the actual enclosing card starts on page 11.
  The list and both source locators are in masonry_context_conflicts.json.
  Extraction preserves actual source hierarchy rather than changing the gold.
  This unresolved dataset inconsistency can depress exact-name metrics.

## Offline results (full frozen DEV120, not a fresh run)
| Method | Previous Basic | Current Basic | Previous Strict | Current Strict |
|---|---:|---:|---:|---:|
| B3 | 55.10% | 55.10% | 38.78% | 38.78% |
| B0 | 55.73% | 60.70% | 41.49% | 47.04% |
| B1 | 54.71% | 60.86% | 42.04% | 48.32% |
| B2 | 63.25% | 71.70% | 51.20% | 58.37% |

B2 per-source Basic/Strict: LABOR_7353 72.34/65.53 (previous 64.00/53.33);
TK_INNER_380 67.82/45.98 (previous 46.24/34.68); TTK_WALLS unchanged
73.68/60.15. B2 242 TP, 101 FP, 90 FN Basic; 197 TP, 146 FP, 135 FN Strict.
Current B2 target Basic 73% not reached. Strict target 56% exceeded in replay.
Archived B2 coverage 113 completed + 7 partial, full denominator 120. TEST40
is the original archived 40 consisting of GESN and outer card, unchanged
49.65/45.39 B2; it does not cover the repaired documents. The offline replay
is a developmental diagnostic and does not establish independent performance,
live model reproducibility or official ADR acceptance.

18 targeted tests passed, including repeated-pass idempotence; changed
modules pass Ruff and mypy; preflight checks for DEV120 and TEST40 passed.

## Install from repo root and verify
    uv run --no-sync python -m pytest -q tests/test_source_consistency.py tests/test_operation_hierarchy.py tests/test_masonry_recovery.py
    uv run --no-sync python scripts/run_experiment.py --dataset DEV120 --check
    uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --check
    uv run --no-sync python scripts/replay_source_consistency.py --out results/masonry_recovery_replay.json

Use a fresh output filename, and a fresh run name for paid experiments.
No paid experiment was launched. No API key, input data, predictions or
database is included.
