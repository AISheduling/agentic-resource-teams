"""Bounded, row-local review and resumable partial outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

spec = importlib.util.spec_from_file_location("nir_v14", Path(__file__).with_name("runtime.py"))
assert spec is not None and spec.loader is not None
_runtime_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_runtime_module)
v: RuntimeNamespace = _runtime_module
original_run_one: Callable[..., Record | None] = v.run_one
original_manifest: Callable[..., Record] = v.manifest
ROOT = Path("results/dev120/runs")
# Fixed before a live experiment. No adaptive thresholds based on gold labels.
ROWS_PER_REVIEW = 2
DRAFT_PER_REVIEW = 8
TABLE_THRESHOLD = 4
METHODS = ("B3", "B0", "B1", "B2")


def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
    config = original_manifest(args, rows)
    config["protocol"] = "extraction-v15"
    config["hashes"][Path(__file__).resolve().relative_to(Path.cwd()).as_posix()] = v.sha(
        Path(__file__)
    )
    config["review_partition"] = dict(
        rows=ROWS_PER_REVIEW, draft=DRAFT_PER_REVIEW, table_threshold=TABLE_THRESHOLD
    )
    return config


def review_batches(text: str) -> list[tuple[str, str, set[int], set[Any]]]:
    """Preserve global draft IDs and row spans, never split a row across requests."""
    prefix, data = text.rsplit("\n", 1)
    p = json.loads(data)
    spans = p["spans"]
    draft = p.get("draft", [])
    table_count = sum(isinstance(s, dict) for s in spans.values())
    # Only split large structured fragments, not ordinary prose.
    if table_count < TABLE_THRESHOLD and not (table_count and len(draft) > DRAFT_PER_REVIEW):
        return [("review", text, set(map(int, spans)), {d["id"] for d in draft})]
    groups = []
    current: list[str] = []
    edges = 0
    for key in spans:
        count = sum(d["span"] == int(key) for d in draft)
        if current and (len(current) >= ROWS_PER_REVIEW or edges + count > DRAFT_PER_REVIEW):
            groups.append(current)
            current, edges = [], 0
        current.append(key)
        edges += count
    if current:
        groups.append(current)
    result = []
    for group in groups:
        ids = set(map(int, group))
        local = dict(p, spans={k: spans[k] for k in group})
        local["draft"] = [d for d in draft if d["span"] in ids]
        inv = p.get("inventory", {})
        works = [d for d in inv.get("works", []) if d["span"] in ids]
        resources = [d for d in inv.get("resources", []) if d["span"] in ids]
        wid, rid = {d["id"] for d in works}, {d["id"] for d in resources}
        links = [d for d in inv.get("links", []) if d["work_id"] in wid and d["resource_id"] in rid]
        local["inventory"] = dict(works=works, resources=resources, links=links)
        local["unlinked_ids"] = [
            d
            for d in p.get("unlinked_ids", [])
            if d.get("id") in wid | rid or (d.get("work_id") in wid and d.get("resource_id") in rid)
        ]
        if "resource_role_candidates" in p:
            local["resource_role_candidates"] = [
                d for d in p["resource_role_candidates"] if d["span"] in ids
            ]
        # Prefix contains existing few-shot examples and general/subject dictionaries.
        # Retain them so methods remain comparable.
        scoped = (
            prefix + "\nReview only the supplied span numbers. Draft ids are global; "
            "do not renumber. Do not modify other rows.\n"
            + json.dumps(local, ensure_ascii=False, separators=(",", ":"))
        )
        result.append(
            ("review_rows_" + "_".join(group), scoped, ids, {d["id"] for d in local["draft"]})
        )
    return result


def scoped_edits(
    reply: Record, spans: set[int], draft_ids: set[int]
) -> tuple[dict[str, list[Record]], list[Record]]:
    """Reject malformed or out-of-batch edits instead of silently applying them."""
    answer = v.json_answer(reply)
    keys = ("add", "update", "drop", "flag")
    if not any(k in answer for k in keys):
        raise ValueError("review schema")
    valid: dict[str, list[Record]] = {k: [] for k in keys}
    rejected = []
    for k in keys:
        items = answer.get(k, [])
        if not isinstance(items, list):
            raise ValueError("review edit array")
        for item in items:
            ident = item.get("span" if k == "add" else "id") if isinstance(item, dict) else None
            if k == "add" and isinstance(ident, str) and ident.isdigit():
                ident = int(ident)
            if type(ident) is not int or ident not in (spans if k == "add" else draft_ids):
                rejected.append({"operation": k, "reason": "outside_review_batch"})
                continue
            valid[k].append(item)
    return valid, rejected


def safe_error(exc: Exception) -> Record:
    """Log exception type and a safe description, not URL/auth/body text."""
    e: Record = v.error_metadata(exc)
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        e["cause_type"] = type(cause).__name__
        # Underlying error messages may contain credentials or source content.
        # Keep only recognized transport diagnostics, never arbitrary exception text.
        known = (
            "timed out",
            "timeout",
            "connection reset",
            "connection refused",
            "remote disconnected",
            "server disconnected",
            "name resolution",
            "certificate verify failed",
            "broken pipe",
            "unexpected eof",
            "connection closed",
            "network unreachable",
        )
        msg = str(cause).casefold()
        e["cause_message"] = next((x for x in known if x in msg), "unclassified transport cause")
    return e


def fetch_request(
    db: sqlite3.Connection,
    method: str,
    row: Record,
    phase: str,
    model: str,
    send: Sender,
    text: str,
) -> Record | None:
    fid = row["fragment_id"]
    key = method, fid, phase
    digest = hashlib.sha256(text.encode()).hexdigest()
    cached = db.execute(
        "SELECT data FROM attempts WHERE method=? AND fid=? AND phase=? AND received=1", key
    ).fetchone()
    if cached:
        result: Record = json.loads(cached[0])
        if result.get("prompt_sha256") != digest:
            raise v.PausedError("Cached prompt differs; use a new run")
        return result
    meta = dict(
        fragment_id=fid,
        phase=phase,
        prompt_sha256=digest,
        prompt_chars=len(text),
        estimated_input_tokens=(len(text) + 2) // 3,
        max_tokens=4096,
    )
    for attempt in (1, 2):
        start = time.perf_counter()
        stamp = datetime.now().astimezone().isoformat()
        print(f"  {phase}, attempt {attempt}, chars={len(text)}", flush=True)
        try:
            response = send(model, text, 4096)
        except (v.WindowClosedError, v.PausedError):
            raise
        except Exception as exc:
            err = safe_error(exc)
            record = dict(
                **err,
                **meta,
                started=stamp,
                retry_number=attempt,
                finished=datetime.now().astimezone().isoformat(),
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
                v.atomic(
                    ROOT.parent / "transport_state" / "last_limit.json",
                    {"received": time.time(), "retry_after": err.get("retry_after")},
                )
                raise v.PausedError(
                    f"Rate limit. Retry-After: {err.get('retry_after', 'unknown')}"
                ) from None
            if err["error"] not in (
                "APIConnectionError",
                "APITimeoutError",
                "TimeoutError",
                "ConnectionError",
            ) and status not in (500, 502, 503, 504):
                raise v.PausedError(f"Gateway paused: {err['error']} HTTP {status}") from None
            if attempt == 2:
                return None
            print(f"  {err['error']}. One retry in 60 s.", flush=True)
            time.sleep(60)
            continue
        record = dict(
            **response,
            **meta,
            started=stamp,
            retry_number=attempt,
            finished=datetime.now().astimezone().isoformat(),
        )
        try:
            _, record["response_json_format"] = v.decode_response(record)
        except (ValueError, TypeError, RecursionError) as exc:
            record["response_json_format"] = "invalid"
            record["response_json_error"] = str(exc)[:240]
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


def fetch(
    db: sqlite3.Connection,
    method: str,
    row: Record,
    phase: str,
    model: str,
    send: Sender,
    draft: list[Record] | None = None,
    inventory: Record | None = None,
) -> Record | None:
    text = v.prompt(row, method, phase == "review", draft, phase, inventory)
    if phase != "review":
        return fetch_request(db, method, row, phase, model, send, text)
    batches = review_batches(text)
    combined: dict[str, list[Record]] = {k: [] for k in ("add", "update", "drop", "flag")}
    outcomes: list[Record] = []
    pause = None
    for name, scoped, spans, ids in batches:
        try:
            reply = fetch_request(db, method, row, name, model, send, scoped)
        except (v.PausedError, v.WindowClosedError) as exc:
            pause = str(exc)
            break
        if reply is None:
            outcomes.append(dict(phase=name, status="transport_error"))
            continue
        try:
            valid, rejected = scoped_edits(reply, spans, ids)
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            outcomes.append(dict(phase=name, status="invalid_response", reason=str(exc)[:160]))
            continue
        for key in combined:
            combined[key].extend(valid[key])
        outcomes.append(
            dict(phase=name, status="scope_error" if rejected else "ok", rejected=rejected)
        )
    # Missing review never erases validated Primary + inventory recovery.
    complete = len(outcomes) == len(batches) and all(
        x["status"] != "transport_error" for x in outcomes
    )
    quality_ok = complete and all(x["status"] == "ok" for x in outcomes)
    return dict(
        raw=json.dumps(combined, ensure_ascii=False),
        finish_reason="stop",
        phase="review",
        review_complete=complete,
        review_quality_ok=quality_ok,
        review_batches=outcomes,
        review_batches_expected=len(batches),
        review_pause=pause,
        review_successes=sum(x["status"] in ("ok", "scope_error") for x in outcomes),
    )


def run_one(
    db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
) -> Record | None:
    # Original v14 validates, merges and restores edges using source evidence.
    r = original_run_one(db, method, row, model, send)
    if r is None:
        return None
    if method == "B3":
        r["execution_status"] = "completed"
        return r
    # v14 may select primary if the merged review failed validation, losing
    # composite metadata. Read the review records through a small capture hook.
    info = REVIEW_INFO.pop((method, row["fragment_id"]), {})
    r.update({k: val for k, val in info.items() if k.startswith("review_")})
    review_ok = bool(info.get("review_complete"))
    r["execution_status"] = "completed" if review_ok else "partial"
    if not review_ok or not info.get("review_quality_ok"):
        r["status"] = "partial"
        r["review_status"] = "incomplete"
        if not info.get("review_successes"):
            r["selected_phase"] = "primary_recovery"
    return r


REVIEW_INFO: dict[tuple[str, str], Record] = {}


def capture_fetch(
    db: sqlite3.Connection,
    method: str,
    row: Record,
    phase: str,
    model: str,
    send: Sender,
    draft: list[Record] | None = None,
    inventory: Record | None = None,
) -> Record | None:
    r = fetch(db, method, row, phase, model, send, draft, inventory)
    if phase == "review" and r is not None:
        REVIEW_INFO[method, row["fragment_id"]] = r
    return r


def comparison(out: Path, rows: list[Record]) -> Record:
    """Full-set and shared-completed scores; available partial predictions clearly marked."""
    gold = {r["fragment_id"]: r for r in rows}
    all_pred = {}
    coverage = {}
    for method in METHODS:
        path = out / f"{method}.jsonl"
        pred = {r["fragment_id"]: r for r in v.read_jsonl(path)} if path.exists() else {}
        if not path.exists():
            continue
        all_pred[method] = pred
        done = {fid for fid, r in pred.items() if r.get("execution_status") == "completed"}
        coverage[method] = dict(
            expected=len(gold),
            available=len(pred),
            completed=len(done),
            partial=sorted(set(pred) - done),
            missing=sorted(set(gold) - set(pred)),
        )
    common = set(gold)
    for pred in all_pred.values():
        common &= {fid for fid, r in pred.items() if r.get("execution_status") == "completed"}
    record = dict(
        coverage=coverage,
        common_methods=list(all_pred),
        common_fragment_ids=sorted(common),
        full_including_partial={m: v.score_all(gold, p)[0] for m, p in all_pred.items()},
        common_completed={
            m: v.score_all({fid: gold[fid] for fid in common}, {fid: pred[fid] for fid in common})[
                0
            ]
            for m, pred in all_pred.items()
        }
        if common
        else {},
    )
    v.atomic(out / "comparison_v15.json", record)
    return record


def execute(
    db: sqlite3.Connection,
    out: Path,
    rows: list[Record],
    config: Record,
    send: Sender,
    log: bool = True,
) -> None:
    v.init(db)
    incomplete = []
    for method in METHODS:
        print(f"=== {method} ===", flush=True)
        path = out / f"{method}.jsonl"
        result = {r["fragment_id"]: r for r in v.read_jsonl(path)} if path.exists() else {}
        consecutive = 0
        try:
            for i, row in enumerate(rows, 1):
                fid = row["fragment_id"]
                if result.get(fid, {}).get("execution_status") == "completed":
                    continue
                print(f"{method} {i}/{len(rows)} {fid}", flush=True)
                r = run_one(db, method, row, config["model"], send)
                if r is None:
                    consecutive += 1
                    print("  deferred: no validated Primary", flush=True)
                else:
                    result[fid] = r
                    print(f"  {r['status']}: {len(r['relations'])} relations", flush=True)
                    consecutive = 0 if r["execution_status"] == "completed" else consecutive + 1
                if r is not None and r.get("review_pause"):
                    raise v.PausedError(r["review_pause"])
                if consecutive >= 3:
                    raise v.PausedError("Three consecutive incomplete fragments; check gateway")
                if i % 5 == 0:
                    current = {x["fragment_id"]: x for x in rows if x["fragment_id"] in result}
                    print("Partial Basic:", v.score_all(current, result)[0]["basic"], flush=True)
                    v.export(db, method, out, result)
        finally:
            # Preserve previously exported results when a resume stops early.
            path = out / f"{method}.jsonl"
            previous = {r["fragment_id"]: r for r in v.read_jsonl(path)} if path.exists() else {}
            for fid, r in result.items():
                if (
                    previous.get(fid, {}).get("execution_status") != "completed"
                    or r["execution_status"] == "completed"
                ):
                    previous[fid] = r
            result = previous
            attempts = v.export(db, method, out, result)
            comparison(out, rows)
        done = sum(r["execution_status"] == "completed" for r in result.values())
        print(f"{method}: {done}/{len(rows)} completed; {len(result)} available", flush=True)
        if done < len(rows):
            incomplete.append(method)
            # Do not produce a final report or block other baselines.
            continue
        record = v.report(db, method, out, rows, result, config, attempts, log)
        # v14's cost counter only recognizes the exact "review" phase.
        record["cost"]["review_attempts"] = sum(r["phase"].startswith("review") for r in attempts)
        v.atomic(out / f"{method}_report.json", record)
        if log and record.get("run_id"):
            from mlflow.tracking import MlflowClient

            MlflowClient().log_metric(
                record["run_id"],
                "review_attempts_including_batches",
                record["cost"]["review_attempts"],
            )
        print(method, record.get("run_id", "offline"), "F1", record["metrics"]["basic"], flush=True)
    if incomplete:
        raise v.PausedError(
            "Incomplete methods: " + ", ".join(incomplete) + ". Resume to fill gaps."
        )
    print("ALL EXPERIMENTS FINISHED", flush=True)


original_subset = v.subset


def subset60(rows: list[Record], pilot: bool = False) -> list[Record]:
    selected: list[Record] = original_subset(rows, True)
    known = {r["fragment_id"] for r in selected}
    buckets: dict[str, list[Record]] = {}
    for r in rows:
        if r["fragment_id"] not in known:
            doc = r["fragment_id"].split(":")[0]
            buckets.setdefault(doc, []).append(r)
    for items in buckets.values():
        items.sort(
            key=lambda r: hashlib.sha256(("dev60-v15:" + r["fragment_id"]).encode()).hexdigest()
        )
    while len(selected) < 60:
        for doc in sorted(buckets):
            if buckets[doc] and len(selected) < 60:
                selected.append(buckets[doc].pop(0))
        if not any(buckets.values()) and len(selected) < 60:
            raise ValueError("Not enough unique DEV fragments")
    return selected


def configure() -> None:
    v.ROOT = ROOT
    v.METHODS = METHODS
    v.manifest = manifest
    v.fetch = capture_fetch
    v.execute = execute
