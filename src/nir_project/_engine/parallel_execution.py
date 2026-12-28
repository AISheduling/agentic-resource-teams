"""Four concurrent fragment pipelines; globally spaced API starts."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.graph_setup as entry
from nir_project._engine.contracts import BudgetTransport
from nir_project.data_io import Record

v, p = entry.v, entry.p
WORKERS = 4


def install() -> None:
    entry.configure()
    v._v188_targeted = True
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["transport"] = "parallel-4-global-interval"
        path = Path(__file__).resolve().relative_to(Path.cwd())
        m["hashes"][path.as_posix()] = v.sha(path)
        return m

    v.manifest = manifest

    def execute(
        db: sqlite3.Connection,
        out: Path,
        rows: list[Record],
        config: Record,
        send: BudgetTransport,
        log: bool = True,
    ) -> None:
        v.init(db)
        gate = send.gateway
        lock = threading.Lock()
        stopped = threading.Event()
        local = threading.local()
        last: list[float | None] = [None]

        cooldown_until = [0.0]

        def parallel_send(model: str, text: str, max_tokens: int) -> Record:
            while True:
                with lock:
                    if stopped.is_set():
                        raise v.PausedError("Parallel run stopped")

                    now = time.monotonic()

                    interval_wait = (
                        max(0.0, gate.interval - (now - last[0])) if last[0] is not None else 0.0
                    )

                    wait = max(
                        interval_wait,
                        cooldown_until[0] - now,
                        0.0,
                    )

                    if gate.end_at is not None:
                        remaining = (gate.end_at - datetime.now(gate.end_at.tzinfo)).total_seconds()

                        if remaining < wait + gate.timeout:
                            stopped.set()
                            raise v.WindowClosedError("Insufficient time before cutoff")

                    if send.used >= send.limit:
                        stopped.set()
                        raise v.PausedError("Local call cap reached")

                    if wait <= 0:
                        if not hasattr(local, "gateway"):
                            local.gateway = v.Gateway(
                                interval=gate.interval,
                                timeout=gate.timeout,
                                end_at=gate.end_at,
                                enable_thinking=gate.enable_thinking,
                            )

                        local.gateway.last_started = None
                        send.used += 1
                        last[0] = time.monotonic()

                        print(
                            f"    API {send.used}/{send.limit}",
                            flush=True,
                        )

                if wait > 0:
                    stopped.wait(wait)
                    continue

                try:
                    result: Record = local.gateway(model, text, max_tokens)
                    return result

                except Exception as exc:
                    if getattr(exc, "status_code", None) != 429:
                        raise

                    response = getattr(exc, "response", None)
                    headers = getattr(response, "headers", {})

                    try:
                        retry_after = float(headers.get("retry-after", 60))
                    except (ValueError, TypeError):
                        retry_after = 60.0

                    import math

                    if not math.isfinite(retry_after):
                        retry_after = 60.0

                    retry_after = max(60.0, retry_after)

                    with lock:
                        cooldown_until[0] = max(
                            cooldown_until[0],
                            time.monotonic() + retry_after,
                        )

                    print(
                        f"    HTTP 429 | Retry-After: {retry_after:.0f}s | All workers waiting",
                        flush=True,
                    )

        def task(method: str, row: Record) -> Record | None:
            if stopped.is_set():
                raise v.PausedError("Parallel run stopped")
            with closing(sqlite3.connect(out / "state.sqlite", timeout=60)) as worker_db:
                try:
                    result: Record | None = p.run_one(
                        worker_db, method, row, config["model"], parallel_send
                    )
                    if result and result.get("review_pause"):
                        print(
                            f"DEFERRED {method} {row['fragment_id']}: {result['review_pause']}",
                            flush=True,
                        )
                    return result
                except v.WindowClosedError:
                    stopped.set()
                    raise
                except v.PausedError as exc:
                    if str(exc) == "Cached prompt differs; use a new run":
                        print(
                            f"DEFERRED CACHE CONFLICT: {method} {row['fragment_id']}",
                            flush=True,
                        )
                        return None
                    stopped.set()
                    raise
                finally:
                    worker_db.commit()

        incomplete = []
        for method in p.METHODS:
            path = out / f"{method}.jsonl"
            results = {r["fragment_id"]: r for r in v.read_jsonl(path)} if path.exists() else {}
            pending = iter(
                r
                for r in rows
                if results.get(r["fragment_id"], {}).get("execution_status") != "completed"
            )
            error = None
            pool = cf.ThreadPoolExecutor(max_workers=1 if method == "B3" else WORKERS)
            active: dict[Future[Record | None], Record] = {}

            def submit(
                pending: Iterator[Record] = pending,
                active: dict[Future[Record | None], Record] = active,
                pool: ThreadPoolExecutor = pool,
                method: str = method,
            ) -> None:
                row = next(pending, None)
                if row is not None and not stopped.is_set():
                    active[pool.submit(task, method, row)] = row

            def collect(
                f: Future[Record | None],
                active: dict[Future[Record | None], Record] = active,
                results: dict[str, Record] = results,
                method: str = method,
            ) -> None:
                nonlocal error
                row = active.pop(f)
                try:
                    r = f.result()
                    if r is not None:
                        results[row["fragment_id"]] = r
                        print(method, row["fragment_id"], r.get("status"), flush=True)

                except BaseException as exc:
                    if error is None:
                        error = exc
                    stopped.set()

            try:
                for _ in range(1 if method == "B3" else WORKERS):
                    submit()
                consecutive = 0
                while active:
                    done, _ = cf.wait(active, return_when=cf.FIRST_COMPLETED)
                    for f in done:
                        fid = active[f]["fragment_id"]
                        collect(f)
                        consecutive = (
                            0
                            if results.get(fid, {}).get("execution_status") == "completed"
                            else consecutive + 1
                        )
                        if consecutive >= 3:
                            print(
                                f"WARNING: {consecutive} incomplete fragments. "
                                "Continuing with remaining fragments.",
                                flush=True,
                            )
                    v.export(db, method, out, results)
                    if not stopped.is_set():
                        for _ in done:
                            submit()
            except BaseException as exc:
                stopped.set()
                error = exc
            finally:
                pool.shutdown(wait=True)
                for f in list(active):
                    collect(f)
                attempts = v.export(db, method, out, results)
                p.comparison(out, rows)
            if error is not None:
                raise error
            if sum(
                results.get(r["fragment_id"], {}).get("execution_status") == "completed"
                for r in rows
            ) != len(rows):
                incomplete.append(method)
                continue
            v.report(db, method, out, rows, results, config, attempts, log)
        if incomplete:
            raise v.PausedError("Incomplete methods: " + ", ".join(incomplete))

    v.execute = execute
