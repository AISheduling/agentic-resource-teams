"""Evaluate predictions, counting missing/failed rows as empty responses."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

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
            if pred[fid].get("error") or pred[fid].get("status") == "invalid_response":
                raise ValueError("failed extraction")
            actual[fid] = validate(pred[fid]["relations"], row["text"])
        except (ValueError, KeyError, TypeError):
            errors.append(fid)
            actual[fid] = []
    return {
        name: score(expected, actual, "strict" in name, name.startswith("normalized"))
        for name in ("basic", "strict", "normalized_basic", "normalized_strict")
    }, errors


def diagnostics(gold: dict[str, Record], pred: dict[str, Record]) -> Record:
    statuses: Counter[str] = Counter()
    details: Counter[str] = Counter()
    for fid, row in gold.items():
        p = pred.get(fid)
        if p is None:
            statuses["missing"] += 1
            continue
        if p.get("error"):
            statuses["failed"] += 1
            details[str(p.get("error"))] += 1
            continue
        if p.get("status") == "invalid_response":
            statuses["invalid_response"] += 1
        else:
            try:
                validate(p["relations"], row["text"])
            except (ValueError, KeyError, TypeError):
                statuses["invalid_response"] += 1
            else:
                statuses["partial" if p.get("status") == "partial" else "valid"] += 1
        for rejected in p.get("rejected_relations", []):
            details[str(rejected["reason"])] += 1
    n = len(gold)
    expected = {fid: validate_fragment(row) for fid, row in gold.items()}
    actual: dict[str, list[Record]] = {}
    for fid, row in gold.items():
        candidate = pred.get(fid, {})
        if candidate.get("error") or candidate.get("status") == "invalid_response":
            actual[fid] = []
            continue
        try:
            actual[fid] = validate(candidate["relations"], row["text"])
        except (ValueError, KeyError, TypeError):
            actual[fid] = []
    kinds = ("requires_labor", "requires_equipment", "requires_material", "has_labor_norm")
    by_type = {}
    for kind in kinds:
        g = {fid: [r for r in rels if r["relation"] == kind] for fid, rels in expected.items()}
        a = {fid: [r for r in rels if r["relation"] == kind] for fid, rels in actual.items()}
        by_type[kind] = score(g, a, normalized=True)
    return {
        "expected": n,
        "normalized_basic_by_relation_type": by_type,
        "received": len(pred),
        "status_counts": dict(statuses),
        "error_detail_counts": dict(details),
        "full_valid_rate": statuses["valid"] / n if n else None,
        "usable_rate": (statuses["valid"] + statuses["partial"]) / n if n else None,
        "coverage": len(pred) / n if n else None,
        "complete": len(pred) == n,
        "gold_review_status": dict(
            Counter(str(row.get("review_status", "unspecified")) for row in gold.values())
        ),
        "gold_annotation_provenance": dict(
            Counter(str(row.get("annotation_provenance", "unspecified")) for row in gold.values())
        ),
    }


def main() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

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
    gold, predicted = load(a.gold), load(a.predictions)
    metrics, errors = evaluate(gold, predicted)
    audit = diagnostics(gold, predicted)
    attempt_path = a.predictions.with_name(a.predictions.stem + ".attempts.jsonl")
    attempt_rows = read_jsonl(attempt_path) if attempt_path.exists() else list(predicted.values())
    if attempt_path.exists():
        signatures = {r["run_signature"] for r in attempt_rows + list(predicted.values())}
        if len(signatures) != 1 or any(r["fragment_id"] not in gold for r in attempt_rows):
            raise ValueError("attempt journal does not match predictions")
    audit["attempt_status_counts"] = dict(
        Counter(str(row.get("status", "legacy")) for row in attempt_rows)
    )
    audit["reasoning_nonzero_rows"] = sum(
        isinstance(r.get("reasoning_tokens"), (int, float)) and r["reasoning_tokens"] > 0
        for r in attempt_rows
    )
    audit["transport_errors"] = dict(
        Counter(
            str(row.get("error")) for row in attempt_rows if row.get("status") == "transport_error"
        )
    )
    cost: Record = {
        "expected_rows": len(gold),
        "received_rows": len(predicted),
        "recorded_attempts": len(attempt_rows),
    }
    for field in (
        "elapsed_seconds",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "reasoning_tokens",
    ):
        values = [row[field] for row in attempt_rows if isinstance(row.get(field), (int, float))]
        if values:
            cost[field] = sum(values)
            cost[f"{field}_reported_rows"] = len(values)
    models = sorted({str(r["model"]) for r in predicted.values() if r.get("model")})
    response_models = sorted(
        {str(r["response_model"]) for r in predicted.values() if r.get("response_model")}
    )
    backends = sorted({str(r["backend"]) for r in predicted.values() if r.get("backend")})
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
        mlflow.log_params(
            dict(
                seed=settings.seed,
                method=a.method,
                models=str(models),
                backends=str(backends),
                response_models=str(response_models),
            )
        )
        mlflow.log_metrics(cost)
        mlflow.log_metrics(
            {
                f"{name}_{k}": v
                for name, group in metrics.items()
                for k, v in group.items()
                if v is not None
            }
        )
        mlflow.log_metric("invalid_or_failed", len(errors))
        mlflow.log_metrics({f"diagnostic_{k}": v for k, v in audit["status_counts"].items()})
        mlflow.log_metrics(
            {
                f"diagnostic_{k}": audit[k]
                for k in ("coverage", "full_valid_rate", "usable_rate")
                if audit[k] is not None
            }
        )
        mlflow.set_tag("dataset_complete", str(audit["complete"]))
        mlflow.log_artifact(str(a.config))
        paths = [a.config, a.gold, a.predictions, Path("configs/corpus_map.json")]
        if attempt_path.exists():
            paths.append(attempt_path)
        paths += sorted(Path("configs/dictionaries").glob("*.json"))
        paths += [Path("configs/prompts/extraction.txt"), Path("uv.lock")]
        snapshot = json.loads(Path("configs/source_snapshot.json").read_text(encoding="utf-8"))
        mapping = json.loads(Path("configs/corpus_map.json").read_text(encoding="utf-8"))
        for filename in mapping.values():
            path = Path("data/corpus") / filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["files"][path.as_posix()]:
                raise ValueError(f"source mismatch: {path}")
            paths.append(path)
        result = dict(
            run_id=run.info.run_id,
            commit=commit,
            seed=settings.seed,
            method=a.method,
            metrics=metrics,
            diagnostics=audit,
            cost=cost,
            models=models,
            backends=backends,
            response_models=response_models,
            invalid_or_failed=errors,
            hashes={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(a.output))
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
