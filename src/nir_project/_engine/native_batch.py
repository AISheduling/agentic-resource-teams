"""Durable provider Batch waves. Same requests/parser as sequential.
A provider 24h window is distinct from the laboratory local cutoff."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record


class Pending(BaseException):
    pass


def request_id(method: str, fid: str, phase: str, prompt: str) -> str:
    return hashlib.sha256(
        json.dumps([method, fid, phase, prompt], ensure_ascii=False).encode()
    ).hexdigest()


def payload(model: str, text: str) -> Record:
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def ingest(
    db: sqlite3.Connection,
    pending: dict[str, Record],
    batch_id: str,
    lines: list[str],
    decode: Callable[[Record], Record],
) -> set[Any]:
    """Idempotent import, including failures; transaction per response."""
    seen = set()
    for line in lines:
        if not line.strip():
            continue
        x = json.loads(line)
        ident = x.get("custom_id")
        if ident not in pending or ident in seen:
            raise ValueError("Unexpected/duplicate custom_id")
        seen.add(ident)
        meta = pending[ident]
        response = x.get("response") or {}
        body = response.get("body") or {}
        ok = response.get("status_code") == 200 and bool(body.get("choices"))
        choice = body["choices"][0] if ok else {}
        usage = body.get("usage") or {}
        record = dict(
            fragment_id=meta["fid"],
            phase=meta["phase"],
            prompt_sha256=meta["digest"],
            batch_id=batch_id,
            custom_id=ident,
            prompt_chars=meta["chars"],
            prompt_utf8_bytes=meta["bytes"],
            elapsed_seconds=None,
        )
        if ok:
            record.update(
                raw=choice.get("message", {}).get("content"),
                finish_reason=choice.get("finish_reason"),
                response_model=body.get("model"),
                response_id=body.get("id"),
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                reasoning_tokens=(usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                ),
            )
            try:
                _, record["response_json_format"] = decode(record)
            except (ValueError, TypeError, RecursionError):
                record["response_json_format"] = "invalid"
        else:
            error = x.get("error") or body.get("error") or {}
            record.update(
                error="BatchRequestError",
                status="transport_error",
                http_status=response.get("status_code"),
                cause_type=error.get("code") if isinstance(error, dict) else None,
            )
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS batch_imports (batch_id TEXT,custom_id "
                "TEXT,PRIMARY KEY(batch_id,custom_id))"
            )
            fresh = db.execute(
                "INSERT OR IGNORE INTO batch_imports VALUES(?,?)", (batch_id, ident)
            ).rowcount
            if fresh:
                db.execute(
                    "INSERT OR IGNORE INTO attempts(method,fid,phase,received,data) "
                    "VALUES(?,?,?,?,?)",
                    (
                        meta["method"],
                        meta["fid"],
                        meta["phase"],
                        int(ok),
                        json.dumps(record, ensure_ascii=False),
                    ),
                )
    return seen


def install_batch(
    v: RuntimeNamespace,
    p: RuntimeNamespace,
    server_window_approved: bool = False,
) -> None:
    original_fetch: Callable[..., Record | None] = p.fetch_request
    original_execute: Callable[..., None] = v.execute

    def execute(
        db: sqlite3.Connection,
        out: Path,
        rows: list[Record],
        config: Record,
        send: Sender,
        log: bool = True,
    ) -> None:
        import sys

        from openai import OpenAI

        from nir_project.baseline.gateway import BASE_URL

        v.init(db)
        client = OpenAI(
            api_key=os.environ["LITELLM_API_KEY"], base_url=BASE_URL, max_retries=0, timeout=120
        )
        directory = out / "batch_transport"
        directory.mkdir(exist_ok=True)
        end = v.deadline(sys.argv[sys.argv.index("--end-at") + 1])
        limit = int(sys.argv[sys.argv.index("--max-calls") + 1])

        def check_window() -> None:
            if (end - datetime.now(end.tzinfo)).total_seconds() < 120:
                raise v.PausedError(
                    "Batch local cutoff reached. Resume same run; submitted jobs may "
                    "continue server-side."
                )

        def durable(state: Path, job: Record) -> None:
            v.atomic(state, job)

        def finish(state: Path, job: Record) -> None:
            if not job.get("id"):
                raise v.PausedError(
                    "Ambiguous Batch submission. Reconcile provider job before resuming; "
                    "do not resubmit."
                )
            while True:
                check_window()
                batch = client.batches.retrieve(job["id"])
                print("Batch", batch.id, batch.status, flush=True)
                if batch.status in ("completed", "failed", "expired", "cancelled"):
                    break
                time.sleep(30)
            pending = job["pending"]
            lines = []
            for file_id in (
                getattr(batch, "output_file_id", None),
                getattr(batch, "error_file_id", None),
            ):
                if file_id:
                    lines.extend(client.files.content(file_id).text.splitlines())
            seen = ingest(db, pending, batch.id, lines, v.decode_response)
            # Every submitted request is accounted for, even when provider omitted it.
            missing = [
                json.dumps({"custom_id": i, "error": {"code": "missing_batch_result"}})
                for i in pending
                if i not in seen
            ]
            ingest(db, pending, batch.id, missing, v.decode_response)
            job["done"] = True
            job["status"] = batch.status
            durable(state, job)
            if batch.status == "failed":
                raise v.PausedError("Provider batch failed; see durable batch journal.")
            if any(
                json.loads(line).get("response", {}).get("status_code") == 429
                for line in lines
                if line.strip() and isinstance(json.loads(line).get("response"), dict)
            ):
                raise v.PausedError("Batch rate limit; wait before resume.")

        # Import an already-submitted wave before collecting anything new. This
        # survives partial DB import and a changed pending set after interruption.
        for state in sorted(directory.glob("*.json")):
            job = json.loads(state.read_text(encoding="utf-8"))
            if not job.get("done"):
                finish(state, job)
        while True:
            pending: dict[str, Record] = {}

            def collect(
                db: sqlite3.Connection,
                method: str,
                row: Record,
                phase: str,
                model: str,
                send: Sender,
                text: str,
                pending: dict[str, Record] = pending,
            ) -> Record | None:
                fid = row["fragment_id"]
                digest = hashlib.sha256(text.encode()).hexdigest()
                cached = db.execute(
                    "SELECT data FROM attempts WHERE method=? AND fid=? AND phase=? AND received=1",
                    (method, fid, phase),
                ).fetchone()
                if cached:
                    return original_fetch(db, method, row, phase, model, send, text)
                failed = db.execute(
                    "SELECT count(*) FROM attempts WHERE method=? AND fid=? AND phase=? "
                    "AND received=0",
                    (method, fid, phase),
                ).fetchone()[0]
                if failed >= 2:
                    return None
                ident = request_id(method, fid, phase, text)
                pending[ident] = {
                    "method": method,
                    "fid": fid,
                    "phase": phase,
                    "digest": digest,
                    "chars": len(text),
                    "bytes": len(text.encode()),
                    "request": {
                        "custom_id": ident,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": payload(model, text),
                    },
                }
                raise Pending()

            p.fetch_request = collect
            try:
                for method in ("B0", "B1", "B2"):
                    for row in rows:
                        with contextlib.suppress(Pending):
                            p.run_one(db, method, row, config["model"], send)
            finally:
                p.fetch_request = original_fetch
            if not pending:
                break
            count = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
            if count + len(pending) > limit:
                raise v.PausedError("Batch request budget exceeded.")
            check_window()
            if (
                not server_window_approved
                and (end - datetime.now(end.tzinfo)).total_seconds() < 24 * 3600 + 120
            ):
                raise v.PausedError(
                    "Provider completion window is 24h. Use sequential mode, or "
                    "--allow-batch-server-window ONLY if lab authorizes server execution "
                    "beyond local cutoff."
                )
            # Include attempt count: a completed failed wave can be retried once,
            # without confusing it with the previous provider job.
            sig = hashlib.sha256((str(count) + ":" + "".join(sorted(pending))).encode()).hexdigest()
            state = directory / (sig + ".json")
            inp = directory / (sig + ".jsonl")
            if state.exists():
                raise v.PausedError("Batch journal collision; inspect before resubmitting.")
            inp.write_text(
                "".join(
                    json.dumps(x["request"], ensure_ascii=False) + "\n" for x in pending.values()
                ),
                encoding="utf-8",
            )
            with inp.open("rb") as f:
                uploaded = client.files.create(file=f, purpose="batch")
            job = {"input_file_id": uploaded.id, "id": None, "pending": pending, "done": False}
            durable(state, job)
            batch = client.batches.create(
                input_file_id=uploaded.id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
                metadata={"nir_signature": sig},
            )
            job["id"] = batch.id
            durable(state, job)
            finish(state, job)

        # Finalization must never send sequential requests unexpectedly.
        def no_network(*args: object) -> None:
            raise v.PausedError("Uncached request remains; resume after checking batch failures.")

        def final_fetch(
            db: sqlite3.Connection,
            method: str,
            row: Record,
            phase: str,
            model: str,
            send: Sender,
            text: str,
        ) -> Record | None:
            cached = db.execute(
                "SELECT 1 FROM attempts WHERE method=? AND fid=? AND phase=? AND received=1",
                (method, row["fragment_id"], phase),
            ).fetchone()
            return original_fetch(db, method, row, phase, model, send, text) if cached else None

        p.fetch_request = final_fetch
        try:
            return original_execute(db, out, rows, config, no_network, log)
        finally:
            p.fetch_request = original_fetch

    def guarded(
        db: sqlite3.Connection,
        out: Path,
        rows: list[Record],
        config: Record,
        send: Sender,
        log: bool = True,
    ) -> None:
        from openai import APIError

        try:
            return execute(db, out, rows, config, send, log)
        except APIError as exc:
            raise v.PausedError(
                "Batch gateway "
                + type(exc).__name__
                + " HTTP "
                + str(getattr(exc, "status_code", None))
                + "; no automatic sequential fallback. Inspect batch journal."
            ) from None

    v.execute = guarded
