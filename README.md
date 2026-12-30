
# Extracting work–resource relations from masonry specifications


Which resources does a construction task require, in what quantities and under what conditions? This semester project tests whether domain knowledge helps a language model answer these questions from Russian construction standards and process charts. Each extracted relation should include a supporting quote, document, page and character offsets.


## Quick start without an API key

Use Python 3.12, Git and uv. Run these PowerShell commands from the repository root. They install locked dependencies, verify the frozen data and validate both experiment configurations without sending text to a model.

```powershell
uv sync --locked
$env:PYTHONHASHSEED = "0"
$env:PYTHONUTF8 = "1"
$env:MLFLOW_DISABLE_TELEMETRY = "true"
uv run --no-sync python scripts/prepare_data.py
uv run --no-sync python scripts/run_experiment.py --dataset DEV120 --check
uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --check
```

Both checks should print `CHECK OK`. Run the local B3 baseline below for a first result.

## Repository layout

| Path | Contents |
|---|---|
| [src/nir_project/](src/nir_project/) | Extraction, retrieval, normalization and evaluation |
| [scripts/](scripts/) · [tests/](tests/) | Commands and regression tests |
| [configs/](configs/) | Prompts, dictionaries, source map and retrieval settings |
| [data/](data/) · [results/](results/) | Corpus, annotations, prepared splits and experiment outputs |
| [notebooks/](notebooks/) | Retrieval experiments |
| [Decisions](docs/adr/) · [Meetings](docs/meetings/) · [Reading log](docs/reading-log.md) | Research records |
| [.github/](.github/) | CI workflows and contribution templates |

## Data

The checkout includes [page text](data/corpus/), [source metadata](configs/corpus_map.json), [gold annotations](data/annotations/) and [frozen inputs](data/prepared/). The six sources cover GESN 2022, the mason occupational standard, work organization cards, two wall construction charts and a chart covering lintel installation. Synthetic records are separate from these sources.

- **DEV120** contains 120 development fragments. **TEST40** contains the original 40 control fragments. The team reviewed TEST40 during development, so it cannot serve as a blind holdout.
- For visual verification, obtain the original PDFs from the project archive and place them in `data/sources/` locally. Preparation prints their checksums when present and leaves the annotations intact. Keep raw PDFs, keys and run logs out of Git.

## Experiments

### Extraction on fixed fragments

All methods receive the same fragments and source context. B0–B2 use the same model. Comparing B2 with B0 measures the combined effect of adding general and domain knowledge. B3 provides an independent rule-based baseline.

| Method | Information used |
|---|---|
| B0 | Text, context and output schema |
| B1 | B0 plus units and quantity expressions |
| B2 | B1 plus canonical operations, resources, occupations, synonyms and triggers |
| B3 | Local dictionaries, regular expressions and linking rules |

**Local run.** Keep the environment settings from Quick start. Use a unique run name. Set the PR number to the relevant pull request. Change the dataset to `DEV120` to repeat on the development split.

```powershell
$run = "rules_" + (Get-Date -Format "yyyyMMdd_HHmmss")
uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --methods B3 --run $run --pr 2 --execute
uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --methods B3 --run $run --status
uv run --no-sync python scripts/evaluate.py --dataset TEST40 --run $run
```

**Optional paid run.** B0–B2 send source excerpts to Selectel. Only proceed with approval to share the data and incur charges. Set `SELECTEL_API_KEY` in the current shell using a secret manager. The example allows up to 12 hours. To resume, reuse the same name and settings with a fresh cutoff. Run one extraction process at a time.

```powershell
uv sync --locked --extra gateway
$end = (Get-Date).AddHours(12).ToString("o")
uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --methods B0 B1 B2 --run selectel_trial --pr 2 --execute --approve-split --allow-source-transfer --end $end
uv run --no-sync python scripts/run_experiment.py --dataset TEST40 --methods B0 B1 B2 --run selectel_trial --status
```

### Retrieval

Retrieval is evaluated separately on partially judged queries. A correct extraction from a supplied fragment does not demonstrate that retrieval can find it. Run BM25 from a committed checkout. To compare E5 vectors and hybrid reciprocal rank fusion, install `uv sync --locked --extra vector`, provide the configured model and use [the corresponding YAML files](configs/retrieval/) with distinct output paths.

```powershell
uv run --no-sync python scripts/run_experiment.py retrieval --config configs/retrieval/bm25.yaml --output results/retrieval/bm25.json --pr 2
```

## Evaluation and MLflow

**Basic** matches the work, relation type and resource name. **Strict** also checks quantities, units, the normalization basis, grades, technical properties, conditions and alternatives. Matches are one-to-one. Micro F1 uses total TP, FP and FN across fragments. The primary metric is Strict F1. The target for B2 versus B0 is a gain of at least 5 percentage points with a Strict Precision loss of at most 2 points.

New runs write to `results/<split>/runs/<name>/`. Keep `protocol.json`, the Git revision, seed, coverage and MLflow run ID together. Use [the environment example](.env.example) for settings. For the default local store, launch the UI and open the address it prints.

```powershell
uv run --no-sync mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Archived B3 results

These rows come from the original reports. They identify historical runs, not a fresh evaluation of the current branch. Protocol paths are relative to the archived results root. The current TEST40 was labeled OLD_TEST40 in that archive.

| Split | Commit | Configuration | Seed | MLflow run ID | Basic F1 | Strict F1 |
|---|---|---|---:|---|---:|---:|
| DEV120 | `3de199b` | `dev120/protocol.json` | 42 | `a2d7c41714884f0ebcea0fad78e5f2f3` | 55.10% | 38.78% |
| TEST40 | `3de199b` | `test40/protocol.json` | 42 | `718b512eb372445f908e0d8b3a2b4b3d` | 56.06% | 56.06% |

The [full report](docs/experiment_report.md) separates scores on all saved predictions, including partial responses, from scores on fragments completed by every method. Some historical LLM runs lack a final ID. To recompute scores without an API, put the original prediction files in `results/dev120/` and `results/test40/`. A clean checkout omits these files.

```powershell
uv run --no-sync python scripts/evaluate.py --dataset DEV120
uv run --no-sync python scripts/evaluate.py --dataset TEST40
```

## Checks and contributions

CI runs `uv sync --locked` and `make check`. With Make installed, run `uvx pre-commit install` once per clone to enable the hooks. On Windows, run the individual checks from the same PowerShell session as Quick start.

```powershell
uv run --no-sync ruff format --check .
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest -rs
```

The offline tests verify both splits, B3 relation fingerprints and simulated B0–B2 responses. Five tests require historical results and skip when absent. The source-title word order has a known strict `xfail`. To replay the archive, set `NIR_ARCHIVE_DIR` to a root with `dev120/` and `test40/`, each containing `B0.jsonl` through `B3.jsonl`, `metrics.json` and `state.sqlite`. A missing or incomplete explicitly selected archive fails the checks.


## LLM assistants

Codex assisted with debugging, test preparation and documentation. Qwen is the extraction model for B0–B2. The author is responsible for validating changes, source evidence and reported results.

## License

[MIT](LICENSE) covers the project code. Source documents retain their own terms of use.
