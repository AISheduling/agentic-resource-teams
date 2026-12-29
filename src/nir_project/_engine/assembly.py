"""Assemble the shared source-grounded pipeline for execution and cached replay."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Callable

# ruff: noqa: E501  # Literal model prompts and source-pattern contracts.
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import nir_project._engine.bounded_batches as runner
import nir_project._engine.recovery_setup as previous
import nir_project._engine.runtime as base_runtime
from nir_project._engine.adjudication import run as adjudicate
from nir_project._engine.attribute_review import review
from nir_project._engine.continuations import continuation_guard, continuation_support, enrich
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.reconciliation import reconcile, resolve_item
from nir_project._engine.response_parser import bind_parser
from nir_project._engine.source_consistency import repair
from nir_project._engine.source_rows import enrich as source_enrich
from nir_project._engine.source_rows import model_context
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

MODEL_CONTEXT = ContextVar("v1912_model_context", default=True)


def configure(
    parallel: bool = False, source_repair: bool = False
) -> tuple[RuntimeNamespace, RuntimeNamespace]:
    if not getattr(base_runtime, "_v1912_installed", False):
        base_runtime.parse = bind_parser(base_runtime)
    v, p = previous.configure(parallel)
    v._source_repair_enabled = source_repair
    if getattr(v, "_v1912_installed", False):
        return v, p
    v._v1912_installed = True
    v._v1912_capture_raw_attributes = True
    # Retain transport, journaling, the selected GESN geometry, and B3.
    # Run grouped Attributes exactly once, after all relationship recovery.
    v._v191_targeted = False
    from nir_project.core import table_roles

    old_segments: Callable[..., list[Record]] = v.segments

    def segments(row: Record) -> list[Record]:
        cs = old_segments(row)
        if not MODEL_CONTEXT.get():
            return cs
        source = v.method_input(row)
        cs = enrich(source, cs)
        return model_context(source, cs) if v._source_repair_enabled else cs

    v.segments = table_roles.segments = segments
    old_prompt: Callable[..., str] = v.prompt

    def scoped_prompt(
        row: Record,
        method: str,
        review: bool = False,
        draft: list[Record] | None = None,
        phase: str | None = None,
        inventory: Record | None = None,
    ) -> str:
        raw = old_prompt(row, method, review, draft, phase, inventory)
        if method == "B3" or not v._source_repair_enabled:
            return raw
        scopes = {
            str(c["span"]): c["source_operation_scope"]
            for c in segments(row)
            if c.get("source_operation_scope") and c["kind"] != "non_assertion"
        }
        if not scopes:
            return raw
        prefix, payload = raw.rsplit("\n", 1)
        obj = json.loads(payload)
        obj["source_operation_scopes"] = scopes
        return prefix + "\n" + json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    v.prompt = scoped_prompt

    v.continuation_policy = continuation_guard
    before_support: Callable[..., bool] = v.entity_supported

    def support(row: Record, e: Record, kind: str, c: Record) -> bool:
        if continuation_support(e, kind, c):
            return True
        if kind == "work" and c.get("v1912_antecedent"):
            from nir_project.core.grounding import match_words

            if match_words(e.get("name", ""), c["v1912_antecedent"]["quote"]):
                return True
        return before_support(row, e, kind, c)

    v.entity_supported = support
    # Resolve explicit names and row-scoped source IDs before the legacy
    # v16 batch filter. Unknown bare IDs remain rejected, not invented.
    prior: Callable[..., Record | None] = runner.bounded_request

    def request(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        r = prior(db, method, row, phase, model, send, text)
        if r is None or not phase.startswith(("primary_rows_", "review_rows_")):
            return r
        import json

        try:
            local = json.loads(text.rsplit("\n", 1)[1])
            obj = v.json_answer(r)
            key = "items" if phase.startswith("primary") else "add"
            inv = local.get("inventory", {})
            for index, item in enumerate(obj.get(key, [])):
                fixed = resolve_item(item, inv, keep_ids=True)
                if fixed and str(fixed["span"]) in local.get("spans", {}):
                    obj[key][index] = fixed
            return dict(r, raw=json.dumps(obj, ensure_ascii=False))
        except (ValueError, TypeError, KeyError, AttributeError):
            return r

    runner.bounded_request = request
    runner.BASE = runner.BASE.replace(
        "Условие применимости кода хранится в контексте варианта, а conditions относится к конкретной связи; не дублируй квалификатор заголовка в attributes.",
        "Условие применимости выбранного кода сохраняется в norm_source; conditions описывает условие конкретной связи, подтверждённое её строкой. Не копируй условия другого кода.",
    )
    # The previous prompt wrappers are retained; add a focused contract
    # inside the actual bounded batch, not a discarded textual prefix.
    old_payload: Callable[..., Record] = runner.local_payload

    def local_payload(payload: Record, group: list[str]) -> Record:
        obj = old_payload(payload, group)
        obj["v1912_policy"] = (
            "Для «То же» используй проверенную цепочку v1912_continuation; "
            "действие наследуется, объект и условия заменяются локальными. "
            "Не копируй значения соседней строки. Для «при этом», «для этого», "
            "«данная операция» привязывай ресурс к указанной операции. "
            "Если ID не найден, укажи явные work/name/type и span. "
            "Проверь каждый несвязанный ресурс, отклонённую пару и локальные столбцы; "
            "не сочетай все работы со всеми ресурсами. Сохраняй вариант и характеристики."
        )
        if v._source_repair_enabled:
            if "source_operation_scopes" in obj:
                obj["source_operation_scopes"] = {
                    k: scope for k, scope in obj["source_operation_scopes"].items() if k in group
                }
            obj["source_consistency_policy"] = (
                "Различай объем всего объекта, единицу работы, норму расхода и количество ресурса. "
                "Не умножай норму на объем работ. В таблице не заполняй пустые ячейки из другой строки. "
                "В явно описанном сложном процессе сохраняй связь с основной работой и детали этапа; "
                "самостоятельные операции не объединяй. Не создавай повторную связь с тем же ресурсом "
                "из той же строки при Recovery. Различай самостоятельные нормы, марки и варианты. "
                "Учитывай инструменты из явного перечня, не добавляй неподтвержденные ресурсы. "
                "В source_operation_scope заголовок карты задает основную работу, раздел задает этап. "
                "В графике трудового процесса самостоятельные операции не объединяй. "
                "К-1 и К-2 — идентификаторы работников, не разряды и не количество; сверяй roster текущей карты. "
                "Условия записывай с сохранением отрицания, периода, границ и единиц; не переноси условия между этапами."
            )
        return obj

    runner.local_payload = local_payload
    before: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        token = MODEL_CONTEXT.set(method != "B3")
        try:
            result = before(db, method, row, model, send)
            if result is None or method == "B3":
                return result
            import json

            attempts = [
                json.loads(a[0])
                for a in db.execute(
                    "SELECT data FROM attempts WHERE method=? AND fid=? AND received=1 ORDER BY seq",
                    (method, row["fragment_id"]),
                )
            ]
            decisions: list[Record] = []
            failures: list[Record] = []
            if result.get("execution_status") == "completed":
                extra, failures, decisions = adjudicate(
                    v, runner, db, method, v.method_input(row), model, send, result, attempts
                )
                attempts.extend(extra)
            result = reconcile(v, row, result, attempts, method)
            result["v1912_unlinked_review"] = decisions
            result["v1912_unlinked_pending"] = failures
            chunks: list[Record] = []
            if v._source_repair_enabled:
                chunks = source_enrich(v.method_input(row), v.segments(v.method_input(row)))
                result = repair(row, chunks, result)
                result["source_consistency_before_attributes"] = result["source_consistency_audit"]
            result = review(v, runner, db, method, row, model, send, result)
            if v._source_repair_enabled:
                result = repair(row, chunks, result)
            if failures:
                result["execution_status"] = result["status"] = "partial"
            return result
        finally:
            MODEL_CONTEXT.reset(token)

    p.run_one = run_one
    old_manifest: Callable[..., Record] = v.manifest

    def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
        m = old_manifest(args, rows)
        m["protocol"] = "extraction-v19.12-context-recovery-attributes"
        for name in (
            "assembly.py",
            "continuations.py",
            "reconciliation.py",
            "attribute_review.py",
            "source_measures.py",
            "response_parser.py",
            "adjudication.py",
            "runtime.py",
            "source_consistency.py",
            "source_rows.py",
            "operation_hierarchy.py",
            "alternative_guard.py",
            "masonry_recovery.py",
        ):
            path = Path("src/nir_project/_engine") / name
            m["hashes"][path.as_posix()] = v.sha(path)
        return m

    v.manifest = manifest
    return v, p
