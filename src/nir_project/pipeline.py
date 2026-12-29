"""One experiment interface for frozen DEV120 and the original TEST40."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nir_project._engine.assembly import configure
from nir_project._engine.evaluation_helpers import metrics as source_metrics
from nir_project._engine.selectel_transport import gateway_class
from nir_project.data_io import read_jsonl
from nir_project.source_parser import validate_source, verify

METHODS = ("B3", "B0", "B1", "B2")
SPLITS = {
    "DEV120": ("dev120", 120, "eb63a3c37606b38b5f6ac03418ff55b6bee550b8a5ed8efe87b8a0181b464f83"),
    "TEST40": ("test40", 40, "d42452b06c199b9e3b147f1f60c2859c7e77601dc4c1fb1225d518c22bcc46bf"),
}
MODEL = "qwen4-35b-a3b"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def forbidden(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("Network dispatch forbidden during offline operation")


def load_split(dataset: str) -> tuple[Path, list[dict[str, Any]]]:
    name, count, sha = SPLITS[dataset]
    path = Path("data/prepared") / f"{name}.jsonl"
    require(digest(path) == sha, f"Frozen split hash differs: {path}")
    rows = read_jsonl(path)
    require(
        len(rows) == count and len({r["fragment_id"] for r in rows}) == count,
        f"Wrong fragment count: {path}",
    )
    return path, rows


def preflight(v: Any, dataset: str) -> tuple[Path, list[dict[str, Any]]]:
    verify(require_pdf=True)
    path, rows = load_split(dataset)
    for row in rows:
        v.validate_fragment(row)
        validate_source(row)
        chunks = v.segments(v.method_input(row))
        require(
            all(
                c["v195_norm"]["status"] not in {"unresolved_target", "table_code_conflict"}
                for c in chunks
                if "v195_norm" in c
            ),
            f"Unresolved norm: {row['fragment_id']}",
        )
    return path, rows


def read_predictions(path: Path) -> dict[str, Any]:
    rows = read_jsonl(path) if path.exists() else []
    result = {r["fragment_id"]: r for r in rows}
    require(len(result) == len(rows), f"Duplicate predictions: {path}")
    return result


def summarize(v: Any, rows: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    gold = {r["fragment_id"]: r for r in rows}
    predictions = {m: read_predictions(out / f"{m}.jsonl") for m in METHODS}
    present = {m: pred for m, pred in predictions.items() if pred}
    complete = {
        m: {fid for fid, r in pred.items() if r.get("execution_status") == "completed"}
        for m, pred in present.items()
    }
    for pred in present.values():
        require(pred.keys() <= gold.keys(), "Unexpected prediction IDs")
    common = set.intersection(*complete.values()) if complete else set()
    result: dict[str, Any] = {
        "coverage": {},
        "full_including_partial": {},
        "available": {},
        "by_source": {},
        "common_completed": {},
        "common_fragment_ids": sorted(common),
    }
    for m, pred in present.items():
        result["coverage"][m] = {
            "expected": len(gold),
            "available": len(pred),
            "completed": len(complete[m]),
            "partial": sorted(pred.keys() - complete[m]),
            "missing": sorted(gold.keys() - pred.keys()),
        }
        result["full_including_partial"][m] = v.score_all(gold, pred)[0]
        result["available"][m] = v.score_all({fid: gold[fid] for fid in pred}, pred)[0]
        if common:
            result["common_completed"][m] = v.score_all(
                {fid: gold[fid] for fid in common}, {fid: pred[fid] for fid in common}
            )[0]
        # Missing predictions count as invalid/failed under the original evaluator.
        full = {fid: pred.get(fid, {"relations": [], "status": "invalid_response"}) for fid in gold}
        result["by_source"][m] = source_metrics(v, rows, full)
    return result


def status(v: Any, rows: list[dict[str, Any]], out: Path, methods: list[str]) -> None:
    summary = summarize(v, rows, out)
    for method in methods:
        c = summary["coverage"].get(method)
        if not c:
            print(f"{method}: 0/{len(rows)} available")
            continue
        scores = summary["available"][method]
        print(
            f"{method}: {c['completed']}/{len(rows)} completed | "
            f"Basic={scores['basic']['f1']:.6f} Strict={scores['strict']['f1']:.6f}"
        )
    print(f"Common completed fragments: {len(summary['common_fragment_ids'])}")


def new_manifest(
    v: Any, rows: list[dict[str, Any]], dataset: str, source: Path, pr: str, max_calls: int
) -> dict[str, Any]:
    v.SOURCE = source
    config: dict[str, Any] = v.manifest(
        SimpleNamespace(model=MODEL, interval=0.25, timeout=120, pr=pr), rows
    )
    # Original prompt/audit keys remain unchanged to preserve model inputs.
    config.update(
        protocol="source-grounded-extraction",
        source_consistency="pdf-row-masonry-recovery-v3",
        dataset=dataset,
        source_sha256=digest(source),
        provider="selectel",
        base_url="https://api.tf.selcloud.ru/v1",
        expected_response_model="qwen4-35b-a3b-fp8",
        reasoning_effort="none",
        workers=4,
        max_calls_per_invocation=max_calls,
        python_hash_seed=0,
    )
    config["hashes"]["scripts/run_experiment.py"] = digest(Path("scripts/run_experiment.py"))
    for directory in ("src/nir_project", "scripts", "configs"):
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                config["hashes"][path.as_posix()] = digest(path)
    return config


def install_report(v: Any, dataset: str) -> None:
    def report(
        db: Any,
        method: str,
        out: Path,
        rows: list[dict[str, Any]],
        results: dict[str, Any],
        config: dict[str, Any],
        attempts: list[dict[str, Any]],
        log: bool,
    ) -> dict[str, Any]:
        gold = {r["fragment_id"]: r for r in rows}
        scores, errors = v.score_all(gold, results)
        record = {
            "dataset": dataset,
            "method": method,
            "metrics": scores,
            "by_source": source_metrics(v, rows, results),
            "invalid_or_failed": errors,
            "commit": config["commit"],
            "seed": config["seed"],
            "prediction_sha256": digest(out / f"{method}.jsonl"),
            "protocol_hash": v.fingerprint(config),
            "cost": {
                k: sum(a[k] for a in attempts if isinstance(a.get(k), (int, float)))
                for k in ("elapsed_seconds", "input_tokens", "output_tokens", "total_tokens")
            },
        }
        path = out / f"{method}_report.json"
        if log:
            import mlflow

            with mlflow.start_run(run_name=f"{dataset}-{method}") as run:
                mlflow.set_tags(
                    {
                        "stage": "extraction",
                        "dataset": dataset,
                        "model_family": method,
                        "pr": str(config["pr"]),
                        "commit": config["commit"],
                        "provider": "local" if method == "B3" else "selectel",
                    }
                )
                mlflow.log_params(
                    {
                        "seed": config["seed"],
                        "model": MODEL,
                        "protocol_hash": record["protocol_hash"],
                        "source_sha256": config["source_sha256"],
                    }
                )
                mlflow.log_metrics(
                    {
                        f"{k}_{n}": x
                        for k, fields in scores.items()
                        for n, x in fields.items()
                        if isinstance(x, (int, float))
                    }
                )
                record["run_id"] = run.info.run_id
                v.atomic(path, record)
                mlflow.log_artifact(str(out / "protocol.json"))
                mlflow.log_artifact(str(path))
        v.atomic(path, record)
        return record

    v.report = report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPLITS, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--run", help="Separate name for a new/resumable run")
    parser.add_argument("--sha256", help="Optional exact approved split digest")
    parser.add_argument("--end", help="ISO timestamp with timezone")
    parser.add_argument("--pr", default="unassigned")
    parser.add_argument("--max-calls", type=int, default=2400)
    parser.add_argument("--approve-split", action="store_true")
    parser.add_argument("--allow-source-transfer", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("check", "status", "execute"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    require(args.run is None or re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.run), "Invalid run")
    require(1 <= args.max_calls <= 2400, "Invalid call cap")
    v, p = configure(parallel=True, source_repair=True)
    source, rows = load_split(args.dataset)
    if args.sha256:
        require(digest(source) == args.sha256.lower(), "Split hash mismatch")
    root = Path("results") / SPLITS[args.dataset][0]
    out = root / "runs" / args.run if args.run else root
    if args.status:
        status(v, rows, out, args.methods)
        return
    preflight(v, args.dataset)
    config = new_manifest(v, rows, args.dataset, source, args.pr, args.max_calls)
    if args.check:
        print(f"CHECK OK: {len(rows)} fragments. No API dispatch.")
        return
    require(args.run, "Use --run NAME; archived predictions are read-only")
    paid = any(m != "B3" for m in args.methods)
    require(os.getenv("PYTHONHASHSEED") == "0", "Set PYTHONHASHSEED=0")
    if paid:
        require(
            args.approve_split and args.allow_source_transfer and args.end,
            "Explicit split approval, source transfer permission and cutoff required",
        )
        require(bool(os.getenv("SELECTEL_API_KEY")), "SELECTEL_API_KEY missing")
        require(datetime.fromisoformat(args.end).tzinfo is not None, "ISO timezone required")
    out.mkdir(parents=True, exist_ok=True)
    shared = Path("results/transport_state")
    shared.mkdir(parents=True, exist_ok=True)
    from nir_project._engine import transport

    v.ROOT = p.ROOT = transport.ROOT = Path("results/dev120")
    with closing(sqlite3.connect(shared / "active.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        v.check_limit()
        manifest = out / "protocol.json"
        if manifest.exists():
            old = json.loads(manifest.read_text(encoding="utf-8"))
            require(
                all(
                    old.get(k) == val
                    for k, val in config.items()
                    if k not in ("commit", "working_tree_changes")
                ),
                "Protocol changed; choose a different run",
            )
            config = old
        else:
            require(not (out / "state.sqlite").exists(), "State exists without protocol")
            v.atomic(manifest, config)
        os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
        import mlflow

        mlflow.set_tracking_uri(v.load_settings().mlflow_tracking_uri)
        mlflow.set_experiment(v.load_settings().mlflow_experiment_name)
        install_report(v, args.dataset)
        p.comparison = lambda target, subset: v.atomic(
            target / "comparison.json", summarize(v, subset, target)
        )
        with closing(sqlite3.connect(out / "state.sqlite", timeout=60)) as db:
            v.init(db)
            p.METHODS = tuple(dict.fromkeys(args.methods))
            if paid:
                v.Gateway = gateway_class(v)
                gateway = v.Gateway(timeout=120, interval=0.25, end_at=v.deadline(args.end))
                try:
                    v.execute(db, out, rows, config, v.Budget(gateway, args.max_calls))
                except (v.PausedError, v.WindowClosedError, KeyboardInterrupt) as exc:
                    print("PAUSED:", exc)
            else:
                pred = read_predictions(out / "B3.jsonl")
                for row in rows:
                    fid = row["fragment_id"]
                    if pred.get(fid, {}).get("execution_status") != "completed":
                        pred[fid] = p.run_one(db, "B3", row, MODEL, forbidden)
                        v.export(db, "B3", out, pred)
                v.report(db, "B3", out, rows, pred, config, [], True)
            v.atomic(out / "comparison.json", summarize(v, rows, out))
    status(v, rows, out, args.methods)


if __name__ == "__main__":
    main()
