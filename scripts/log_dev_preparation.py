"""Register a completed or partial private preparation run, not benchmark quality."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from nir_project.config import load_settings
from nir_project.data_io import read_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--journal", type=Path, required=True)
    p.add_argument("--drafts", type=Path)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--kind", choices=["annotation", "queries"], required=True)
    p.add_argument("--pr", required=True)
    a = p.parse_args()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        p.error("commit tracked changes first")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    rows = read_jsonl(a.journal)
    if not rows or len({r["run_signature"] for r in rows}) != 1:
        p.error("expected a nonempty journal with one run signature")
    settings = load_settings()
    if not settings.mlflow_tracking_uri.startswith("sqlite:///"):
        p.error("use the private local SQLite store")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    summary = {"attempts": len(rows), "failed": sum(bool(r.get("error")) for r in rows)}
    for field in (
        "elapsed_seconds",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "reasoning_tokens",
    ):
        values = [r[field] for r in rows if type(r.get(field)) in (int, float)]
        if values:
            summary[field] = sum(values)
            summary[field + "_reported_rows"] = len(values)
    if a.drafts:
        drafts = read_jsonl(a.drafts)
        summary["drafts"] = len(drafts)
        if a.kind == "annotation":
            summary["consensus_drafts"] = sum(
                r.get("review_status") == "consensus_draft" for r in drafts
            )
            summary["empty_consensus"] = sum(
                r.get("review_status") == "consensus_empty_needs_review" for r in drafts
            )
        else:
            summary["query_candidates"] = sum(len(r.get("queries", [])) for r in drafts)
    paths = [a.journal, a.config, Path("uv.lock"), Path("configs/prompts/extraction.txt")]
    if a.drafts:
        paths.append(a.drafts)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name="dev-" + a.kind) as run:
        mlflow.set_tags(
            {
                "stage": "data_preparation",
                "dataset": "DEV",
                "model_family": "LLM",
                "commit": commit,
                "pr": a.pr,
            }
        )
        mlflow.log_params(
            {
                "seed": 42,
                "run_signature": rows[0]["run_signature"],
                "model_aliases": str(sorted({r["model"] for r in rows})),
                "response_models": str(sorted({str(r.get("response_model")) for r in rows})),
            }
        )
        mlflow.log_metrics(summary)
        mlflow.log_artifact(str(a.config))
        report = {
            "run_id": run.info.run_id,
            "commit": commit,
            "kind": a.kind,
            "metrics": summary,
            "hashes": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
            "note": "Draft preparation diagnostics, not ground truth or accuracy.",
        }
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(a.output))
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
