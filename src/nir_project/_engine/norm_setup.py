"""Install norm geometry and validate selected columns."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.review_setup as previous
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.norm_geometry import finalise as finalise
from nir_project._engine.norm_geometry import norm_supported
from nir_project._engine.norm_geometry import segments as segments
from nir_project._engine.source_geometry import SNAPSHOT, activate
from nir_project._engine.source_geometry import quality_period as quality_period
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

POLICY = (
    "ГЭСН: для строки с norm_selection.status=verified_column используй только выбранный "
    "value и resource_unit. work_scope и group_heading — подтверждённое название работы; "
    "resource_code_context может находиться вне фрагмента, это не новая связь. "
    "Отсутствие кода ресурса не запрещает норму труда или машинное время с явной единицей. "
    "Код нормы сохраняй в attributes.norm_code; измеритель — эталонный объём работы "
    "и знаменатель нормы, не фактический объём объекта. П — количество по проекту (null). "
    "Пустая/неподтверждённая ячейка не утверждает применение. "
    "Средний разряд работы — не индивидуальный разряд и не численность."
)


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    v, p = previous.configure(parallel)
    if getattr(v, "_v195_installed", False):
        return v, p
    v._v195_installed = True
    activate()
    from nir_project._engine.operation_scope import scoped_segments
    from nir_project.core import table_roles

    def chunks(row: Record) -> list[Record]:
        return segments(v.method_input(row), scoped_segments)

    v.segments = table_roles.segments = chunks
    before_supported: Callable[..., bool] = v.entity_supported

    def supported(row: Record, entity: Record, kind: str, chunk: Record) -> bool:
        if chunk["kind"] == "gesn_norm":
            return norm_supported(entity, kind, chunk)
        return before_supported(row, entity, kind, chunk)

    v.entity_supported = supported

    before_prompt: Callable[..., str] = v.prompt

    def prompt(
        row: Record,
        method: str,
        review: bool = False,
        draft: list[Record] | None = None,
        phase: str | None = None,
        inventory: Record | None = None,
    ) -> str:
        rendered = before_prompt(row, method, review, draft, phase, inventory)
        if any(c["kind"] == "gesn_norm" for c in chunks(row)):
            prefix, payload = rendered.rsplit("\n", 1)
            obj = json.loads(payload)
            # v16+ batching discards the v14 textual prefix. The policy must
            # travel inside the payload to survive all actual batch requests.
            obj["norm_policy"] = POLICY
            return prefix + "\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return rendered

    v.prompt = prompt
    before_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        source = v.method_input(row)
        result = before_run(db, method, source, model, send)
        evidence = chunks(source)
        if result is None:
            return None
        if method != "B3" and source.get("doc_id") == "SRC.TK_OUTER_3":
            result = quality_period(source, result, evidence)
        return finalise(source, evidence, result, method)

    p.run_one = run_one
    # The inherited DEV preview calls v.run_one directly, whereas execution
    # calls p.run_one. Route B3 preview through the exact final wrapper.
    original_preview_run: Callable[..., Record | None] = v.run_one

    def preview_run(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        if method == "B3":
            # p's inherited function holds a direct reference to the original
            # v14 run_one (not the global v.run_one).
            result: Record | None = p.run_one(db, method, row, model, send)
        return result
        return original_preview_run(db, method, row, model, send)

    v.run_one = preview_run
    import nir_project._engine.bounded_batches as runner
    import nir_project._engine.graph_setup as entry

    entry.ROOT = v.ROOT = p.ROOT = runner.ROOT = entry.previous.ROOT = Path("results/dev120/runs")
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v19.5-source"
        for path in (
            Path(__file__),
            Path(__file__).with_name("norm_geometry.py"),
            Path(__file__).with_name("source_geometry.py"),
            SNAPSHOT,
            Path(__file__).with_name("source_checks.py"),
        ):
            m["hashes"][path.resolve().relative_to(Path.cwd()).as_posix()] = v.sha(path)
        m["v195_norm_policy"] = "selected-row-source-v1"
        return m

    v.manifest = manifest
    return v, p
