# Consolidated experiment interface

Status: proposed

## Context

The extraction experiment accumulated separate runner scripts and dependent setup
layers. This makes command selection, reproducibility and maintenance difficult.

## Decision

Use one public extraction runner, one verification command and one evaluation
command. The frozen DEV120 and original TEST40 splits are the primary benchmark.
The shared internal engine preserves transformation order and prompt identities.
Keep original result journals and protocol metadata separate from new-run state.
Provide a common-completed comparison alongside all-available scores.

## Consequences

The original control set is not a fresh independent test set. Cached replay
checks processing equivalence, not remote model determinism. The private engine
requires a later typing and architectural pass; do not change the benchmark
or evaluator to reduce technical debt.
