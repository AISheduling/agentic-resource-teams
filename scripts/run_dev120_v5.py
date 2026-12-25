"""Sequential DEV extraction. Atomic response cache, no implicit pilot or parallel calls."""

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import time
from contextlib import closing
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

from nir_project.baseline.gateway import (
    MODELS,
    Gateway,
    WindowClosedError,
    error_metadata,
    fingerprint,
    json_answer,
)
from nir_project.baseline.local_nlp import extract
from nir_project.config import load_settings
from nir_project.data_io import method_input, prediction_record, read_jsonl, write_jsonl
from nir_project.evaluation.run_evaluation import diagnostics, evaluate
from nir_project.extraction.compact import DICTS, resource_scores, summary
from nir_project.extraction.compact import parse as parse_compact
from nir_project.extraction.normalization import load_dictionary
from nir_project.extraction.schema import validate_fragment

PROMPT = Path("configs/prompts/extraction_v5.txt")


def spans(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+(?=[А-ЯЁA-Z])|\n+", text) if s.strip()]


def prompt(row, method, review=False):
    data = {k: row[k] for k in ("context", "target_norm_code") if row.get(k)}
    data["spans"] = dict(enumerate(spans(row["text"]), 1))
    parts = [PROMPT.read_text(encoding="utf-8").strip()]
    if DICTS[method]:
        parts.append(
            "Словари только для понимания терминов: "
            + json.dumps(
                {k: load_dictionary(k) for k in DICTS[method]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    if review:
        parts.append(
            "Начни с предметов и профессий. Для каждого проверь, в какой работе его используют. "
            "Разбери все строки таблицы по заголовку."
        )
    else:
        parts.append("Кто выполняет работу, чем и из чего? Проверь также каждую строку таблицы.")
    if "target_norm_code" in data:
        parts.append("В таблице бери только столбец target_norm_code.")
    parts.append(json.dumps(data, ensure_ascii=False))
    return "\n".join(parts)


def parse(row, reply):
    try:
        answer = json_answer(reply)
    except (ValueError, TypeError, KeyError, RecursionError):
        return parse_compact(row, reply)
    items = answer.get("items")
    if not isinstance(items, list):
        return parse_compact(row, reply)
    chunks = spans(row["text"])
    for item in items:
        if not isinstance(item, dict) or "span" not in item:
            continue
        idx = item["span"]
        if isinstance(idx, str) and re.fullmatch(r"[1-9][0-9]{0,5}", idx):
            idx = int(idx)
        item["quote"] = chunks[idx - 1] if type(idx) is int and 1 <= idx <= len(chunks) else None
    return parse_compact(row, {**reply, "raw": json.dumps(answer, ensure_ascii=False)})


SOURCE = Path("data/prepared/dev_120_source_checked.jsonl")
ROOT = Path("results/local/dev120_v5")
METHODS = ("B3", "B0", "B1", "B2")


def deadline(value):
    """HH:MM means today on the user's computer. Never silently extend by 24 hours."""
    if re.fullmatch(r"[0-2]\d:[0-5]\d", value):
        value = datetime.now().date().isoformat() + "T" + value
    end = datetime.fromisoformat(value)
    if end.tzinfo is None:
        end = end.astimezone()
    if end <= datetime.now(end.tzinfo):
        raise ValueError("Cutoff has passed. Set the approved date and time explicitly.")
    return end


def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".jsonl":
        write_jsonl(temp, data)
    else:
        temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(args, rows):
    files = [
        SOURCE,
        PROMPT,
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("uv.lock"),
        Path("configs/corpus_map.json"),
        Path("configs/source_snapshot.json"),
    ]
    files += sorted(Path("configs/dictionaries").glob("*.json"))
    files += sorted(Path("src/nir_project").rglob("*.py"))
    hashes = {p.as_posix(): sha(p) for p in files}
    mapping = json.loads(Path("configs/corpus_map.json").read_text(encoding="utf-8"))
    snapshot = json.loads(Path("configs/source_snapshot.json").read_text(encoding="utf-8"))
    for filename in mapping.values():
        path = Path("data/corpus") / filename
        hashes[path.as_posix()] = sha(path)
        if hashes[path.as_posix()] != snapshot["files"][path.as_posix()]:
            raise ValueError(f"Corpus differs from snapshot: {path}")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        modified = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs", "uv.lock"],
            text=True,
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit, modified = "unknown", ["no Git metadata"]
    return dict(
        protocol="extraction-v5-core",
        requested_fields=["work", "name", "type", "span"],
        model=args.model,
        temperature=0,
        enable_thinking=False,
        max_tokens=4096,
        timeout=args.timeout,
        minimum_interval=args.interval,
        transient_retry=1,
        review_empty_invalid_partial_once=True,
        source=SOURCE.as_posix(),
        count=len(rows),
        hashes=hashes,
        seed=load_settings().seed,
        commit=commit,
        working_tree_changes=modified,
        pr=args.pr,
    )


def init(db):
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
        seq INTEGER PRIMARY KEY, method TEXT, fid TEXT, phase TEXT, received INTEGER, data TEXT)""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS received_once
                  ON attempts(method,fid,phase) WHERE received=1""")
    db.commit()


class PausedError(RuntimeError):
    pass


def next_allowed(value, received_at):
    if not value:
        return None
    try:
        seconds = float(value)
        if math.isfinite(seconds) and seconds >= 0:
            return received_at + seconds
    except (TypeError, ValueError):
        pass
    try:
        return parsedate_to_datetime(str(value)).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def check_limit():
    latest = 0.0
    unknown = False
    for folder in (ROOT.parent / "dev120_v2_pilot", ROOT.parent / "dev120_v2"):
        for path in folder.glob("*.attempts.jsonl"):
            rows = read_jsonl(path)
            if rows and (
                rows[-1].get("http_status") == 429 or rows[-1].get("error") == "RateLimitError"
            ):
                stamp = next_allowed(rows[-1].get("retry_after"), path.stat().st_mtime)
                latest = max(latest, stamp or 0)
                unknown |= stamp is None
    marker = ROOT.parent / "dev120_v3" / "last_limit.json"
    if marker.exists():
        r = json.loads(marker.read_text(encoding="utf-8"))
        stamp = next_allowed(r.get("retry_after"), r["received"])
        latest = max(latest, stamp or 0)
        unknown |= stamp is None
    if latest > time.time():
        raise PausedError(f"Retry-After: wait at least until {datetime.fromtimestamp(latest)}")
    if unknown:
        print("Previous 429 without Retry-After. Only proceed after lab quota reset.", flush=True)


def fetch(db, method, row, phase, model, send):
    fid = row["fragment_id"]
    key = (method, fid, phase)
    cached = db.execute(
        "SELECT data FROM attempts WHERE method=? AND fid=? AND phase=? AND received=1", key
    ).fetchone()
    if cached:
        return json.loads(cached[0])
    text = prompt(row, method, phase == "review")
    for attempt in (1, 2):
        start = time.perf_counter()
        stamp = datetime.now().astimezone().isoformat()
        print(f"  {phase}, attempt {attempt}", flush=True)
        try:
            response = send(model, text, 4096)
        except WindowClosedError:
            raise
        except Exception as exc:
            err = error_metadata(exc)
            record = dict(
                **err,
                fragment_id=fid,
                phase=phase,
                started=stamp,
                status="transport_error",
                elapsed_seconds=time.perf_counter() - start,
            )
            with db:
                db.execute(
                    "INSERT INTO attempts(method,fid,phase,received,data) VALUES(?,?,?,0,?)",
                    (*key, json.dumps(record, ensure_ascii=False)),
                )
            status = err.get("http_status")
            if status == 429 or err["error"] == "RateLimitError":
                atomic(
                    ROOT.parent / "dev120_v3" / "last_limit.json",
                    {"received": time.time(), "retry_after": err.get("retry_after")},
                )
                raise PausedError(
                    f"Rate limit. Retry-After: {err.get('retry_after', 'unknown')}. "
                    "Wait for the lab quota to reset."
                ) from None
            if err["error"] not in (
                "APIConnectionError",
                "APITimeoutError",
                "TimeoutError",
                "ConnectionError",
            ) and status not in (500, 502, 503, 504):
                raise PausedError(f"Gateway paused: {err['error']} HTTP {status}") from None
            if attempt == 2:
                return None
            print(f"  {err['error']}. One retry in 60 s.", flush=True)
            time.sleep(60)
            continue
        record = dict(
            **response,
            fragment_id=fid,
            phase=phase,
            started=stamp,
            prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        # Save the raw response before parsing. A restart can reparse it locally.
        with db:
            db.execute(
                "INSERT INTO attempts(method,fid,phase,received,data) VALUES(?,?,?,1,?)",
                (*key, json.dumps(record, ensure_ascii=False, allow_nan=False)),
            )
        print(
            f"    finish={record.get('finish_reason')} tokens={record.get('output_tokens')}",
            flush=True,
        )
        return record
    raise AssertionError("unreachable")


def run_one(db, method, row, model, send):
    source = method_input(row)
    if method == "B3":
        start = time.perf_counter()
        rels = extract(source)
        return {
            **prediction_record(source, rels),
            "configuration": "B3",
            "rule_version": "v2",
            "status": "ok" if rels else "empty",
            "elapsed_seconds": time.perf_counter() - start,
        }
    first = fetch(db, method, source, "primary", model, send)
    if first is None:
        return None
    initial = parse(source, first)
    selected, reply = initial, first
    if initial["status"] in ("empty", "invalid_response", "partial"):
        second = fetch(db, method, source, "review", model, send)
        if second is None:
            return None
        check = parse(source, second)
        if initial["status"] == "partial":
            if check["status"] == "ok" and len(check["relations"]) >= len(initial["relations"]):
                selected, reply = check, second
        elif check["status"] != "invalid_response":
            selected, reply = check, second
    return {
        **reply,
        **selected,
        "primary_status": initial["status"],
        "configuration": method,
        "model": model,
        "backend": "lab_gateway",
    }


def export(db, method, out, results):
    attempts = [
        json.loads(r[0])
        for r in db.execute("SELECT data FROM attempts WHERE method=? ORDER BY seq", (method,))
    ]
    if attempts:
        atomic(out / f"{method}.attempts.jsonl", attempts)
    atomic(out / f"{method}.jsonl", list(results.values()))
    return attempts


def score_all(gold, pred):
    metrics, errors = evaluate(gold, pred)
    metrics["resource_only"] = resource_scores(gold, pred)
    return metrics, errors


def report(db, method, out, rows, results, config, attempts, log):
    gold = {r["fragment_id"]: r for r in rows}
    metrics, errors = score_all(gold, results)
    audit = diagnostics(gold, results)
    audit.update(summary(results))
    cost = {
        k: sum(r[k] for r in attempts if isinstance(r.get(k), (float, int)))
        for k in (
            "elapsed_seconds",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "total_tokens",
        )
    }
    cost["attempts"] = len(attempts)
    cost["transport_errors"] = sum(r.get("status") == "transport_error" for r in attempts)
    cost["review_attempts"] = sum(r["phase"] == "review" for r in attempts)
    if method == "B3":
        cost["elapsed_seconds"] = sum(r["elapsed_seconds"] for r in results.values())
    record = dict(
        method=method,
        commit=config["commit"],
        seed=config["seed"],
        config_path=(out / "protocol.json").as_posix(),
        metrics=metrics,
        invalid_or_failed=errors,
        diagnostics=audit,
        cost=cost,
        prediction_sha256=sha(out / f"{method}.jsonl"),
        protocol_hash=fingerprint(config),
    )
    if method != "B3":
        primary = {
            r["fragment_id"]: parse(method_input(gold[r["fragment_id"]]), r)
            for r in attempts
            if r["phase"] == "primary" and r.get("status") != "transport_error"
        }
        record["primary_metrics"] = score_all(gold, primary)[0]
        record["primary_diagnostics"] = summary(primary)
    path = out / f"{method}_report.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if (
            old.get("run_id")
            and old.get("prediction_sha256") == record["prediction_sha256"]
            and old.get("protocol_hash") == record["protocol_hash"]
        ):
            return old
    atomic(path, record)
    if log:
        import mlflow

        with mlflow.start_run(run_name=f"DEV120-v5-core-{method}") as run:
            mlflow.set_tags(
                dict(
                    stage="extraction",
                    dataset="dev_120_source_checked",
                    model_family=method,
                    commit=config["commit"],
                    pr=str(config["pr"]),
                    working_tree_changed=str(bool(config["working_tree_changes"])),
                )
            )
            mlflow.log_params(
                dict(
                    seed=config["seed"],
                    protocol=config["protocol"],
                    model=config["model"] if method != "B3" else "local_nlp_v2",
                    enable_thinking=False,
                    expected_rows=len(rows),
                    protocol_hash=fingerprint(config),
                )
            )
            mlflow.log_metrics(cost)
            for section, prefix in (("metrics", ""), ("primary_metrics", "primary_")):
                if section not in record:
                    continue
                mlflow.log_metrics(
                    {
                        f"{prefix}{name}_{k}": v
                        for name, group in record.get(section, {}).items()
                        for k, v in group.items()
                        if v is not None
                    }
                )
            mlflow.log_metrics({f"rows_{k}": v for k, v in audit["statuses"].items()})
            mlflow.log_metric("invalid_or_failed", len(errors))
            record["run_id"] = run.info.run_id
            atomic(path, record)
            mlflow.log_artifact(str(out / "protocol.json"))
            mlflow.log_artifact(str(path))
    return record


def execute(db, out, rows, config, send, log=True):
    init(db)
    for method in METHODS:
        print(f"=== {method} ===", flush=True)
        saved = out / f"{method}_report.json"
        predictions = out / f"{method}.jsonl"
        if saved.exists() and predictions.exists():
            previous = json.loads(saved.read_text(encoding="utf-8"))
            if (
                previous.get("run_id")
                and previous.get("protocol_hash") == fingerprint(config)
                and previous.get("prediction_sha256") == sha(predictions)
            ):
                print(f"{method} already complete: {previous['run_id']}", flush=True)
                continue
        results = {}
        consecutive = 0
        try:
            for i, row in enumerate(rows, 1):
                fid = row["fragment_id"]
                print(f"{method} {i}/{len(rows)} {fid}", flush=True)
                prediction = run_one(db, method, row, config["model"], send)
                if prediction is None:
                    consecutive += 1
                    print("  deferred after two transport errors", flush=True)
                    if consecutive >= 3:
                        raise PausedError(
                            "Three consecutive transport failures. Check connectivity."
                        )
                    continue
                consecutive = 0
                results[fid] = prediction
                print(
                    f"  {prediction['status']}: {len(prediction['relations'])} relations",
                    flush=True,
                )
                if prediction.get("error_detail"):
                    print("  reason:", prediction["error_detail"], flush=True)
                if i % 10 == 0:
                    export(db, method, out, results)
        finally:
            attempts = export(db, method, out, results)
        if len(results) != len(rows):
            raise PausedError(
                f"{method}: {len(rows) - len(results)} deferred. Resume to fill gaps."
            )
        record = report(db, method, out, rows, results, config, attempts, log)
        print(
            method,
            record.get("run_id", "offline"),
            "F1",
            {k: v["f1"] for k, v in record["metrics"].items()},
            flush=True,
        )
    print("ALL EXPERIMENTS FINISHED", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-at", required=True, help="Local HH:MM today, or full ISO timestamp")
    parser.add_argument("--execute-night", action="store_true")
    parser.add_argument("--allow-source-transfer", action="store_true")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--interval", type=float, default=20)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--pr", default="2")
    parser.add_argument("--run", default="full")
    args = parser.parse_args()
    if not (args.execute_night and args.allow_source_transfer):
        parser.error("Confirm lab window and source transfer")
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", args.run):
        parser.error("Use a short run name with letters, digits, underscores or hyphens")
    if (
        not all(map(math.isfinite, (args.interval, args.timeout)))
        or args.interval < 13
        or args.timeout <= 0
    ):
        parser.error("interval must be >=13 seconds, timeout must be positive")
    try:
        end = deadline(args.end_at)
    except ValueError as exc:
        parser.error(str(exc))
    if not os.getenv("LITELLM_API_KEY"):
        parser.error("Set LITELLM_API_KEY in this terminal")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    rows = read_jsonl(SOURCE)
    if len(rows) != 120 or len({r["fragment_id"] for r in rows}) != 120:
        parser.error("Expected 120 unique DEV fragments")
    for r in rows:
        if not r["fragment_id"].startswith("DEV-"):
            parser.error("Only DEV inputs are allowed")
        validate_fragment(r)
        method_input(r)
    config = manifest(args, rows)
    out = ROOT / args.model.split("/")[-1] / args.run
    out.mkdir(parents=True, exist_ok=True)
    import mlflow

    settings = load_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    gateway = Gateway(
        interval=args.interval, enable_thinking=False, timeout=args.timeout, end_at=end
    )
    print(f"Output: {out} | cutoff: {end.isoformat()} | model: {args.model}", flush=True)
    shared = ROOT.parent / "dev120_v3"
    shared.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(shared / "active.sqlite", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            parser.error("Another v3/v4/v5 process holds the project lock")
        try:
            check_limit()
        except PausedError as exc:
            parser.exit(2, f"{exc}\n")
        path = out / "protocol.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            # Content hashes guard reproducibility, unrelated Git commits are harmless.
            if any(
                old.get(k) != v
                for k, v in config.items()
                if k not in ("commit", "working_tree_changes")
            ):
                parser.error("Configuration or code changed. Choose a new --run name.")
            config = old
        else:
            atomic(path, config)
        try:
            with closing(sqlite3.connect(out / "state.sqlite")) as db:
                if (out / "state.sqlite").stat().st_size:
                    time.sleep(args.interval)
                execute(db, out, rows, config, gateway)
        except (PausedError, WindowClosedError) as exc:
            parser.exit(2, f"{exc} Results saved. Resume with the same run and a valid cutoff.\n")
        except KeyboardInterrupt:
            parser.exit(130, "Interrupted. Completed responses saved.\n")


if __name__ == "__main__":
    main()
