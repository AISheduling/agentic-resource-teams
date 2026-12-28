"""Apply shared source layout facts and lexical table repair."""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.role_setup as previous
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.layout_repair import repair
from nir_project._engine.model_repair import repair as repair_model
from nir_project._engine.model_repair import source_support
from nir_project._engine.table_frames import improve
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record


def configure(parallel: bool = False) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    v, p = previous.configure(parallel)
    if getattr(v, "_v199_installed", False):
        return v, p
    v._v199_installed = True
    # All methods see the same layout facts. The v19.5 chunks function
    # resolves this module-global callable at every stage (inventory,
    # primary, review, final validation); avoid inconsistent span numbering.
    import nir_project._engine.norm_setup as norm_runtime

    old_segments: Callable[..., list[Record]] = norm_runtime.segments

    def segments(row: Record, scoped: Callable[[Record], list[Record]]) -> list[Record]:
        return repair(row, old_segments(row, scoped))

    norm_runtime.segments = segments
    old_support: Callable[..., bool] = v.entity_supported

    def support(row: Record, entity: Record, kind: str, chunk: Record) -> bool:
        return old_support(row, entity, kind, chunk) or source_support(entity, kind, chunk)

    v.entity_supported = support
    old_prompt: Callable[..., str] = v.prompt

    def prompt(
        row: Record,
        method: str,
        review: bool = False,
        draft: list[Record] | None = None,
        phase: str | None = None,
        inventory: Record | None = None,
    ) -> str:
        import json

        rendered = old_prompt(row, method, review, draft, phase, inventory)
        prefix, payload = rendered.rsplit("\n", 1)
        obj = json.loads(payload)
        obj["v199_source_policy"] = (
            "Используй только строки из spans. Для material operation_context — проверенное "
            "название той же работы, base_quantity/base_unit — база расхода; quantity и unit "
            "в cells — количество ресурса. Для equipment purpose — операция назначения, "
            "quantity — число единиц, characteristics/model — не количество. "
            "variant_counts — отдельные варианты, пропуск не ноль. Сохраняй самостоятельные "
            "операции, точные условия и разные разряды. Review не удаляет подтвержденную "
            "связь только из-за иной формулировки; исправляй по цитате."
        )
        return prefix + "\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    v.prompt = prompt
    before: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        src = v.method_input(row)
        result = before(db, method, src, model, send)
        if result is None:
            return None
        return (
            improve(src, v.segments(src), result)
            if method == "B3"
            else repair_model(src, v.segments(src), result)
        )

    p.run_one = run_one
    import nir_project._engine.bounded_batches as runner
    import nir_project._engine.graph_setup as entry

    entry.ROOT = v.ROOT = p.ROOT = runner.ROOT = entry.previous.ROOT = Path("results/dev120/runs")
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v19.9-role-geometry"
        for name in (
            "src/nir_project/_engine/layout_setup.py",
            "src/nir_project/_engine/table_frames.py",
            "src/nir_project/_engine/layout_repair.py",
            "src/nir_project/_engine/model_repair.py",
            "data/prepared/open_table_evidence.json",
        ):
            m["hashes"][name] = v.sha(Path(name))
        return m

    v.manifest = manifest
    return v, p
