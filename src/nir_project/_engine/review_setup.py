"""Install evidence repair and byte-safe relation review."""

from __future__ import annotations

import argparse
import copy
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.scope_setup as previous
from nir_project._engine.bounded_review import install as install_review
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.review_evidence import improve
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    v, p = previous.configure(parallel)
    if getattr(v, "_v193_installed", False):
        return v, p
    v._v193_installed = True
    import nir_project._engine.bounded_batches as runner
    import nir_project._engine.graph_setup as entry

    entry.ROOT = v.ROOT = p.ROOT = runner.ROOT = entry.previous.ROOT = Path("results/dev120/runs")
    install_review(v, runner, p)
    old_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old_run(db, method, row, model, send)
        if result is None or method == "B3":
            return result
        return improve(v, v.method_input(row), result)

    p.run_one = run_one
    # Reporting fix only; leave prediction dictionaries untouched.
    original_summary = v.summary

    def safe_summary(pred: dict[str, Record]) -> Record:
        safe = copy.deepcopy(pred)
        missing = 0
        for row in safe.values():
            for op in row.get("repairs", []):
                if "changes" not in op:
                    op["changes"] = []
                    missing += 1
        result: Record = original_summary(safe)
        result["repairs_without_changes"] = missing
        return result

    v.summary = safe_summary
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v19.3"
        for path in (
            Path(__file__),
            Path(__file__).with_name("review_evidence.py"),
            Path(__file__).with_name("bounded_review.py"),
        ):
            m["hashes"][path.resolve().relative_to(Path.cwd()).as_posix()] = v.sha(path)
        m["v193_review_split"] = {
            "only_oversized": True,
            "target_draft": 8,
            "retry_margin_bytes": 512,
        }
        return m

    v.manifest = manifest
    return v, p
