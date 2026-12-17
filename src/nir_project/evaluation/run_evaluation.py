"""Evaluate predictions, counting missing/failed rows as empty responses."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import mlflow

from nir_project.config import load_settings
from nir_project.data_io import Record, read_jsonl
from nir_project.evaluation.metrics import score
from nir_project.extraction.schema import validate, validate_fragment


def load(path: Path) -> dict[str, Record]:
    rows = read_jsonl(path)
    result = {r["fragment_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate fragment IDs")
    return result


def evaluate(
    gold: dict[str, Record], pred: dict[str, Record]
) -> tuple[dict[str, dict[str, int | float | None]], list[str]]:
    errors = []
    expected, actual = {}, {}
    if pred.keys() - gold.keys():
        raise ValueError("unknown prediction fragment IDs")
    for fid, row in gold.items():
        expected[fid] = validate_fragment(row)
        try:
            if pred[fid].get("error"):
                raise ValueError("failed extraction")
            actual[fid] = validate(pred[fid]["relations"], row["text"])
        except (ValueError, KeyError, TypeError):
            errors.append(fid)
            actual[fid] = []
    return {name: score(expected, actual, name == "strict") for name in ("basic", "strict")}, errors


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("gold", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--method", choices=["B0", "B1", "B2", "B3"], required=True)
    p.add_argument("--pr", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise SystemExit("Commit tracked changes before running a numerical experiment")
    settings = load_settings()
    metrics, errors = evaluate(load(a.gold), load(a.predictions))
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"extraction-{a.method}-{a.gold.stem}") as run:
        mlflow.set_tags(
            dict(
                stage="extraction",
                dataset=a.gold.stem,
                model_family=a.method,
                commit=commit,
                pr=a.pr,
            )
        )
        mlflow.log_params(dict(seed=settings.seed, method=a.method))
        mlflow.log_metrics(
            {
                f"{name}_{k}": v
                for name, group in metrics.items()
                for k, v in group.items()
                if v is not None
            }
        )
        mlflow.log_metric("invalid_or_failed", len(errors))
        mlflow.log_artifact(str(a.config))
        paths = [a.config, a.gold, a.predictions, Path("configs/corpus_map.json")]
        paths += sorted(Path("configs/dictionaries").glob("*.json"))
        paths += [Path("configs/prompts/extraction.txt")]
        result = dict(
            run_id=run.info.run_id,
            commit=commit,
            seed=settings.seed,
            method=a.method,
            metrics=metrics,
            invalid_or_failed=errors,
            hashes={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(a.output))
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
