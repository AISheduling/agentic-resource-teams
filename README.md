# Source-grounded extraction of construction resource requirements

A research prototype for identifying work–resource relations in masonry documents.
B0, B1 and B2 use the same LLM with progressively enriched information; B3 uses local NLP rules.
Retrieval (BM25, E5 vectors and hybrid RRF) and extraction are evaluated separately.

## Setup

Python 3.12 and uv are required. Run commands from the repository root.

```powershell
uv sync --locked --extra gateway
$env:PYTHONHASHSEED = "0"
$env:PYTHONUTF8 = "1"
$env:MLFLOW_DISABLE_TELEMETRY = "true"
uv run python scripts/prepare_data.py
uv run python scripts/run_experiment.py --dataset DEV120 --check
uv run python scripts/run_experiment.py --dataset TEST40 --check
```

The repository includes frozen source text and coordinate snapshots. If original PDFs are present in `data/sources/`, the preparation command also prints their checksums.
The preparation command does not overwrite annotations or regenerate selected fragments.

## Evaluate existing results (no API calls)

The commands below require saved results in `results/dev120/` and `results/test40/`. They are not shipped with a clean checkout.

```powershell
uv run python scripts/evaluate.py --dataset DEV120
uv run python scripts/evaluate.py --dataset TEST40
uv run python scripts/run_experiment.py --dataset TEST40 --status
```

Supply `--output results/test40/metrics.json` to export the per-method and per-document report.
The report distinguishes all saved predictions (including partial outputs) from the common completed subset.
TEST40 is the original 40-fragment control set; prior development used its results, so it is not an independent holdout.

## New experiments

Use a distinct run name. Archived results in the two split directories are read-only.
For B3 (local; no provider credentials):

```powershell
uv run python scripts/run_experiment.py --dataset TEST40 --methods B3 --run rules_check --execute
```

For LLM methods, set SELECTEL_API_KEY in the shell, never in the code or Git, and explicitly approve paid source transfer.

```powershell
$end = (Get-Date).AddHours(12).ToString("o")
uv run python scripts/run_experiment.py --dataset TEST40 --methods B0 B1 B2 --run experiment --execute --approve-split --allow-source-transfer --end $end
```

Resume an interrupted new run using the same name and settings with a fresh cutoff. The archival SQLite databases and prompts are retained for offline provenance; do not resume them under a changed code manifest.
Use `--status --run experiment` to inspect a separate run. MLflow records completed live experiments.

## Retrieval

Run BM25 in a committed checkout (the experiment records the Git commit):

```powershell
uv run python scripts/run_experiment.py retrieval --config configs/retrieval/bm25.yaml --output results/retrieval/bm25.json --pr 1
```

For vector retrieval or hybrid RRF, install the `vector` extra and make the configured embedding model available. The included retrieval configurations and relevance judgments are retained as a separate diagnostic experiment.

## Checks

CI runs `uv sync --locked` followed by `make check`. On Windows with the project environment
already installed, use the equivalent commands from PowerShell:

```powershell
$env:PYTHONHASHSEED = "0"
$env:MLFLOW_DISABLE_TELEMETRY = "true"
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest -rs
```

A clean checkout checks the frozen annotations, compares B3 relations with the archived
fingerprints for both splits, and tests B0, B1 and B2 with local mock responses.
Only tests that read historical results skip when the corresponding archive is absent.
The known source-title word-order regression remains a strict expected failure.

To replay the original experiments offline, point `NIR_ARCHIVE_DIR` to the original results
root containing `dev120/` and `test40/`, each with `B0.jsonl` through `B3.jsonl`,
`metrics.json` and `state.sqlite`. The default root is `results/`. Named subdirectories
under `runs/` are separate experiments. An explicit missing archive or incomplete split
fails validation. Keep these files outside version control.

```powershell
$env:NIR_ARCHIVE_DIR = "D:\path\to\original\results"
try { uv run --no-sync pytest -rs } finally { Remove-Item Env:NIR_ARCHIVE_DIR }
```

See `docs/experiment_report.md` for current results, validation and limitations. Original raw results, including the protocol metadata, have not been rewritten. The separate exploratory evaluation is retained in the original input archive, not used as the primary control set here.
