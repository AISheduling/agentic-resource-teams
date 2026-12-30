# Source consistency extension (consolidated extraction)

Non-destructive extension of the consolidated project snapshot supplied on
2026-12-29. Neither PDF bytes, frozen datasets, evaluator, ADR nor archived
predictions are changed. The legacy configuration remains available for exact
cached replay. The public experiment CLI enables the new source pass for B0–B2,
not B3.

## Source processing

* Internal walls: coordinate-based continuity for the split equipment header on
  pages 20–21, the trailing standard on page 22 and a collapsed equipment row.
  Quality-control parameters, tools, responsible personnel, periods and tolerances
  are stored separately. Only complete target cells can introduce numeric facts.
* External walls: full PDF coordinate snapshot is read independently of the
  legacy B3 snapshot. Equipment alternatives I/II are separate columns;
  material statements distinguish project volume, consumption rate and project
  total; verified header rows are non-assertions. Explicit crew lists bind each
  grade and count to the same profession. Packaging named only as the place from
  which a brick is taken is not an asserted tool. Conditions and tolerances are
  retained as source metadata without inventing numerical resource quantities.
* Walls with lintels: all 42 work-volume data rows in the three sections are
  followed by their row ordinals and geometrically matched headers; ditto chains
  retain the action and use the local object, not previous-row quantities.
  Explicit work measurement bases and project totals are separated. Labor-cost
  columns with more than one component are not summed or silently merged.
* Shared scope normalization and reconciliation: normalize explicit parent
  processes, source-supported material labels, units and role-specific attributes;
  coalesce only same-row compatible edges. Different grades, variants, models,
  conflicting quantities and Boolean expression graphs are protected.

The source_tables_proof.json export preserves physical coordinates and
target/context roles. Some rows remain unclassified (notably the outer-card
factor/coefficient tables, the TTK economic summary and table of contents);
absent or ambiguous cells remain unresolved. It is not a new PDF OCR run.

## Offline diagnostic (no API calls)

| DEV120 method | Basic before | Basic after | Strict before | Strict after |
|---|---:|---:|---:|---:|
| B3 | 55.10% | 55.10% | 38.78% | 38.78% |
| B0 | 46.13% | 49.92% | 27.01% | 40.31% |
| B1 | 44.19% | 50.77% | 26.45% | 40.87% |
| B2 | 55.16% | 61.65% | 35.10% | 50.23% |

B2 has 113 completed + 7 partial archived DEV120 predictions. Full-denominator
metrics include all 120. There were 13 same-row duplicate coalescences. For B2,
TTK_WALLS Basic/Strict are 73.68%/57.14%; TK_INNER_380 43.93%/26.59%.
The outer-wall document is absent from DEV120. The frozen original TEST40 B2
changes from 49.30%/40.85% to 49.65%/41.13%; the outer-card subset changes from
45.10%/33.33% to 45.54%/33.66%. The six-document corpus is not the same as
the source composition of these two frozen splits.

The offline diagnostic applies the deterministic final source pass to saved
predictions. It does not evaluate the new model prompt or reproduce a complete
new B0–B2 run. The overall 73%/56% B2 goal is **not reached** by this diagnostic.
No result should be represented as a new independent test or a passed ADR.

## Installation and verification (PowerShell)

From the repository root, confirm the working tree is backed up and the expected
source files exist; extract the patch archive into that root. The archive has
root-relative paths. The source_patch_manifest.json lists input and output hashes
for the changed code. No new package is required.

    uv run --no-sync python -m pytest -q tests/test_source_consistency.py
    uv run --no-sync python scripts/run_experiment.py --dataset DEV120 --check
    uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --check
    uv run --no-sync python scripts/replay_source_consistency.py --out results/source_consistency_replay.json
    uv run --no-sync python scripts/export_source_tables.py --out results/source_tables_proof.json

The two outputs must not already exist. Both commands are local and do not call
the API. If running a fresh paid experiment, use a unique new run name and approve
the cutoff and source transfer explicitly. Reusing the archived protocol is
invalid because the model context changed. The unmodified original runs are
kept under results/dev120 and results/test40. The old cached-replay tests still
target the legacy protocol.
