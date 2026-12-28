"""Five-relation attribute review; isolated per-relation evidence validation."""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Callable

from nir_project._engine.attribute_validation import (
    apply_fields,
    check_proposals,
    flat,
    needs_call,
)
from nir_project._engine.context_graph import scoped_chunk
from nir_project._engine.contracts import PromptRequest, RuntimeNamespace
from nir_project._engine.relation_validation import validate
from nir_project.baseline.gateway import Sender
from nir_project.core.schema import validate as validate_relation
from nir_project.data_io import Record

MAX_RELATIONS = 5
INSTRUCTION = (
    "Проверь атрибуты каждой фиксированной связи независимо. "
    "source — ссылка на запись sources с цитатой, контекстом и заголовками. "
    "Не меняй работу, ресурс или связь. Не переноси значения между связями. "
    'Верни JSON {"items":[{"id":0,"fields":[{"field":"work_unit","value":"м3","evidence":"д'
    'ословная цитата"}]}]}. '
    "Для каждого входного id верни ровно одну запись; при отсутствии данных fields: []. "
    'Если ни у одной связи нет исправлений, верни {"items":[]}. '
    "Не угадывай. Только JSON."
)
RETRY = "Повтори полный JSON для всех указанных id. Пустые fields допустимы.\n"


def render(jobs: list[Record]) -> str:
    sources = []
    relations = []
    for job in jobs:
        c = job["chunk"]
        source = dict(
            quote=c["quote"],
            context=c.get("condition_context", []),
            headers=c.get("table_header_context", []),
        )
        if source not in sources:
            sources.append(source)
        relations.append(
            dict(
                id=job["index"],
                source=sources.index(source),
                relation=job["item"],
                fields=job["fields"],
            )
        )
    return (
        INSTRUCTION
        + "\n"
        + json.dumps(
            dict(sources=sources, relations=relations), ensure_ascii=False, separators=(",", ":")
        )
    )


def plan_groups(jobs: list[Record], max_bytes: int) -> list[list[Record]]:
    groups = []
    current: list[Record] = []
    for job in jobs:
        trial = current + [job]
        if current and (
            len(trial) > MAX_RELATIONS or len((RETRY + render(trial)).encode()) > max_bytes
        ):
            groups.append(current)
            current = []
        current.append(job)
    if current:
        groups.append(current)
    return groups


def decode_group(
    v: RuntimeNamespace, reply: Record, jobs: list[Record]
) -> dict[int, list[Record]] | None:
    if reply is None or reply.get("finish_reason") != "stop":
        return None
    try:
        data = v.json_answer(reply)
        items = data["items"]
        if not isinstance(items, list):
            return None
        expected = {j["index"] for j in jobs}
        out = {}
        if not items:
            return {i: [] for i in expected}
        for item in items:
            index = item["id"]
            fields = item["fields"]
            if type(index) is not int or index not in expected or index in out:
                return None
            if not isinstance(fields, list) or not all(isinstance(x, dict) for x in fields):
                return None
            # Invalid result structures must never silently become empty fields.
            if any(not {"field", "value", "evidence"} <= x.keys() for x in fields):
                return None
            out[index] = fields
        return out if out.keys() == expected else None
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None


def resolve_group(
    v: RuntimeNamespace,
    request: PromptRequest,
    db: sqlite3.Connection,
    method: str,
    row: Record,
    model: str,
    send: Sender,
    jobs: list[Record],
    max_bytes: int,
) -> tuple[dict[int, list[Record]], set[int]]:
    text = render(jobs)
    ids = {j["index"] for j in jobs}
    if len((RETRY + text).encode()) > max_bytes:
        return {}, ids
    phase = "attributes_group_" + "_".join(str(j["index"]) for j in jobs)
    for suffix, prompt in (("", text), ("_format_retry", RETRY + text)):
        reply = request(db, method, row, phase + suffix, model, send, prompt)
        if reply is None:
            return {}, ids  # preserve transport deferral
        decoded = decode_group(v, reply, jobs)
        if decoded is not None:
            return decoded, set()
    # Only split after two invalid format responses, not transport failures.
    # Stable IDs and phases allow successful smaller groups to use the cache.
    if len(jobs) == 1:
        return {}, ids
    middle = len(jobs) // 2
    a, fa = resolve_group(v, request, db, method, row, model, send, jobs[:middle], max_bytes)
    b, fb = resolve_group(v, request, db, method, row, model, send, jobs[middle:], max_bytes)
    return {**a, **b}, fa | fb


def install(v: RuntimeNamespace, runner: RuntimeNamespace, p: RuntimeNamespace) -> None:
    original: Callable[..., Record | None] = runner.bounded_request
    old: Callable[..., Record | None] = p.run_one

    def run(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old(db, method, row, model, send)
        if (
            not getattr(v, "_v191_targeted", False)
            or not result
            or method == "B3"
            or result.get("execution_status") != "completed"
        ):
            return result
        source = v.method_input(row)
        chunks = {c["span"]: c for c in v.segments(source)}
        result["stage_predictions"]["before_targeted_attributes"] = copy.deepcopy(
            result["relations"]
        )
        audit = []
        pending = False
        jobs = []
        for i, rel in enumerate(result["relations"]):
            item = flat(rel)
            matches = [c for c in chunks.values() if c["quote"] == rel.get("quote")]
            if len(matches) != 1:
                continue
            chunk = scoped_chunk(source, item, matches[0], chunks, result.get("inventory"))
            from nir_project._engine.measure_scope import repair

            changes, scope_audit = repair(item, chunk)
            for field, value in changes.items():
                if field.startswith("attributes."):
                    key = field.split(".", 1)[1]
                    if value is None:
                        item["attributes"].pop(key, None)
                    else:
                        item["attributes"][key] = value
                else:
                    item[field] = value
            repaired = apply_fields(rel, item)
            try:
                validate_relation([repaired], source["text"])
            except (ValueError, TypeError, KeyError):
                item = flat(rel)
                audit.append(dict(index=i, rejected="invalid_scope_repair"))
            else:
                result["relations"][i] = repaired
            audit.append(dict(index=i, scope=scope_audit))
            _, decisions = validate(item, chunk)
            fields = sorted(
                {
                    a["field"]
                    for a in decisions
                    if a["status"] in ("unconfirmed", "ambiguous", "contradicted")
                }
                | {
                    k
                    for k in ("conditions", "work_quantity", "work_unit", "attributes")
                    if not item.get(k)
                }
            )
            if not fields:
                continue
            if not needs_call(item, chunk, decisions):
                audit.append(dict(index=i, skipped="no_unresolved_source_signal"))
                continue
            jobs.append(dict(index=i, item=item, chunk=chunk, fields=fields, rel=rel))
        for group in plan_groups(jobs, runner.MAX_BYTES):
            proposals, failures = resolve_group(
                v, original, db, method, row, model, send, group, runner.MAX_BYTES
            )
            pending |= bool(failures)
            for job in group:
                i = job["index"]
                item = job["item"]
                chunk = job["chunk"]
                rel = job["rel"]
                if i in failures:
                    audit.append(dict(index=i, pending="attribute_group_failed"))
                    continue
                candidate, accepted = check_proposals(item, chunk, proposals[i])
                updated = apply_fields(rel, candidate)
                try:
                    validate_relation([updated], source["text"])
                except (ValueError, TypeError, KeyError):
                    audit.append(dict(index=i, rejected="invalid_attribute_proposal"))
                    continue
                result["relations"][i] = updated
                audit.append(dict(index=i, accepted=accepted, before=item, after=candidate))
        result["attribute_group_sizes"] = [len(g) for g in plan_groups(jobs, runner.MAX_BYTES)]
        result["attribute_review_audit"] = audit
        result["stage_predictions"]["targeted_attributes"] = copy.deepcopy(result["relations"])
        if pending:
            result["execution_status"] = "partial"
            result["status"] = "partial"
        return result

    p.run_one = run
