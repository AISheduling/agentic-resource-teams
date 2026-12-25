"""Sequential, resumable DEV pilot/full extraction runner; no parallel calls."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from nir_project.baseline.gateway import MODELS, Gateway, WindowClosedError
from nir_project.baseline.llm_baseline import prepare, run_gateway
from nir_project.data_io import read_jsonl, write_jsonl
from nir_project.extraction.schema import validate_fragment


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--execute-night", action="store_true")
    p.add_argument("--allow-source-transfer", action="store_true")
    p.add_argument("--end-at", required=True, help="Approved cutoff with timezone")
    p.add_argument("--pilot", action="store_true", help="12 fixed DEV fragments, separate results")
    p.add_argument("--model", default=MODELS[0], choices=MODELS)
    p.add_argument("--interval", type=float, default=13)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--pr", default="2")
    a = p.parse_args()
    if not (a.execute_night and a.allow_source_transfer):
        p.error("Confirm approved time window and source transfer")
    end = datetime.fromisoformat(a.end_at)
    if end.tzinfo is None or end <= datetime.now(end.tzinfo):
        p.error("Provide a future approved cutoff including timezone")
    if not os.getenv("LITELLM_API_KEY"):
        p.error("LITELLM_API_KEY is not set")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        p.error("Commit code changes before running experiments")
    source = Path("data/prepared/dev_120_source_checked.jsonl")
    rows = read_jsonl(source)
    if len(rows) != 120 or len({r["fragment_id"] for r in rows}) != 120:
        p.error("Expected 120 unique DEV fragments")
    for row in rows:
        validate_fragment(row)
    out = Path("results/local/dev120_v2_pilot" if a.pilot else "results/local/dev120_v2")
    out.mkdir(parents=True, exist_ok=True)
    if a.pilot:
        rows = [r for i, r in enumerate(rows) if i in range(0, 120, 10)]
        source = out / "dev_pilot.jsonl"
        write_jsonl(source, rows)
    # Runtime configuration belongs to this run (including actual model and dataset).
    config = out / "experiment.yaml"
    import yaml

    run_config = yaml.safe_load(Path("configs/extraction_dev120.yaml").read_text(encoding="utf-8"))
    run_config.update(
        input=source.as_posix(),
        model=a.model,
        timeout_seconds=a.timeout,
        minimum_interval_seconds=a.interval,
        pilot=a.pilot,
        retry_transient=1,
    )
    run_config["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    run_config["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if config.exists() and yaml.safe_load(config.read_text(encoding="utf-8")) != run_config:
        p.error(
            "Existing run configuration differs; preserve it and use a separate results directory"
        )
    config.write_text(yaml.safe_dump(run_config, allow_unicode=True), encoding="utf-8")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

    def evaluate(method: str, predictions: Path) -> None:
        report = out / f"{method}_report.json"
        if report.exists():
            old = json.loads(report.read_text(encoding="utf-8"))
            if (
                old.get("commit") == run_config["commit"]
                and old.get("hashes", {}).get(str(predictions))
                == hashlib.sha256(predictions.read_bytes()).hexdigest()
                and old.get("hashes", {}).get(str(source))
                == hashlib.sha256(source.read_bytes()).hexdigest()
            ):
                print(f"{method}: saved report reused", flush=True)
                return
        subprocess.run(
            [
                sys.executable,
                "scripts/run_evaluation.py",
                str(source),
                str(predictions),
                "--config",
                str(config),
                "--method",
                method,
                "--pr",
                a.pr,
                "--output",
                str(out / f"{method}_report.json"),
            ],
            check=True,
        )

    # Reuse one Gateway across B0–B2, preserving the pacing between methods.
    gateway = Gateway(interval=a.interval, enable_thinking=False, timeout=a.timeout, end_at=end)
    predictions = out / "B3.jsonl"
    if not predictions.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "nir_project.baseline.local_nlp",
                "--input",
                str(source),
                "--output",
                str(predictions),
            ],
            check=True,
        )
    evaluate("B3", predictions)
    try:
        for method in ("B0", "B1", "B2"):
            print(f"=== {method} ===", flush=True)
            predictions = out / f"{method}.jsonl"
            # Ensure a minimum delay even when resuming in a newly created process.
            if predictions.with_name(predictions.stem + ".attempts.jsonl").exists():
                time.sleep(a.interval)
            run_gateway(
                rows, prepare(rows, method), predictions, a.model, gateway, retry_transient=1
            )
            evaluate(method, predictions)
    except (WindowClosedError, RuntimeError) as exc:
        p.exit(2, f"{exc}; rerun the same command in an approved window to resume.\n")
    print("ALL EXPERIMENTS FINISHED", flush=True)


if __name__ == "__main__":
    main()
