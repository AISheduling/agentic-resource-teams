"""Final grouped attribute verification, strict per-ID response completeness."""

# ruff: noqa: E501  # Literal model prompts and source-pattern contracts.
from __future__ import annotations

import copy
import json
import re
import sqlite3
from collections.abc import Iterator

from nir_project._engine.attribute_validation import apply_fields, check_proposals, flat
from nir_project._engine.context_graph import scoped_chunk
from nir_project._engine.contracts import PromptRequest, RuntimeNamespace
from nir_project._engine.reconciliation import ATTRIBUTE_FIELDS, owner
from nir_project.baseline.gateway import Sender
from nir_project.core.schema import validate
from nir_project.data_io import Record

RULE = (
    "Проверь каждую связь независимо ПОСЛЕ Recovery. Не меняй идентичность работы или ресурса. "
    "Различай количество, численность, разряд, расход, базу нормы, объём работ, м/м²/м³, размеры и условия. "
    "Проверь все fields, в том числе заполненные. Для отсутствующего или неподтверждённого значения "
    "не выдумывай исправление. Используй выбранную колонку ГЭСН и локальную строку таблицы. "
    "Верни ровно один объект на каждый id даже если fields пуст. checked — полный список проверенных полей из входного задания. "
    'Формат {"items":[{"id":0,"checked":["unit"],"fields":[{"field":"unit","value":"м³","evidence":"дословная цитата"}]}]}. '
    "Не переноси значения между строками. Только JSON."
)


def render(jobs: list[Record]) -> str:
    sources, relations = [], []
    for job in jobs:
        c = job["chunk"]
        source = {
            k: c[k]
            for k in (
                "quote",
                "work_context",
                "condition_context",
                "table_header_context",
                "content",
                "v1912_continuation",
                "v195_norm",
            )
            if k in c
        }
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
        RULE
        + "\n"
        + json.dumps(
            dict(sources=sources, relations=relations), ensure_ascii=False, separators=(",", ":")
        )
    )


def decode(
    v: RuntimeNamespace, reply: Record, jobs: list[Record]
) -> dict[int, list[Record]] | None:
    if not reply or reply.get("finish_reason") != "stop":
        return None
    try:
        items = v.json_answer(reply)["items"]
        expected = {j["index"]: set(j.get("fields", [])) for j in jobs}
        if not isinstance(items, list) or len(items) != len(expected):
            return None
        out = {}
        for item in items:
            i = item["id"]
            fields = item["fields"]
            if type(i) is not int or i not in expected or i in out or not isinstance(fields, list):
                return None
            checked = item.get("checked", [])
            if (
                not isinstance(checked, list)
                or any(not isinstance(k, str) for k in checked)
                or len(checked) != len(set(checked))
                or set(checked) != expected[i]
            ):
                return None
            if any(
                not isinstance(f, dict) or not {"field", "value", "evidence"} <= f.keys()
                for f in fields
            ):
                return None
            out[i] = fields
        return out if set(out) == set(expected) else None
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def groups(jobs: list[Record], max_bytes: int) -> Iterator[list[Record]]:
    current: list[Record] = []
    for job in jobs:
        trial = current + [job]
        if current and (len(trial) > 5 or len(render(trial).encode()) > max_bytes - 100):
            yield current
            current = []
        current.append(job)
    if current:
        yield current


def fetch(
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
    prompt = render(jobs)
    ids = {j["index"] for j in jobs}
    phase = "attributes_v1912_" + "_".join(map(str, sorted(ids)))
    if len(prompt.encode()) > max_bytes - 100:
        if len(jobs) == 1:
            return {}, ids
    else:
        for suffix, prefix in (("", ""), ("_retry", "Верни каждый ID. Пустые fields допустимы.\n")):
            reply = request(db, method, row, phase + suffix, model, send, prefix + prompt)
            if reply is None:
                return {}, ids
            decoded = decode(v, reply, jobs)
            if decoded is not None:
                return decoded, set()
    if len(jobs) == 1:
        return {}, ids
    m = len(jobs) // 2
    a, fa = fetch(v, request, db, method, row, model, send, jobs[:m], max_bytes)
    b, fb = fetch(v, request, db, method, row, model, send, jobs[m:], max_bytes)
    return {**a, **b}, fa | fb


def jobs_for(row: Record, chunks: list[Record], result: Record) -> list[Record]:
    spans = {c["span"]: c for c in chunks}
    jobs = []
    for i, rel in enumerate(result["relations"]):
        c = owner(row, chunks, rel)
        if c is None:
            # Keep an explicit unresolved job; the fragment cannot be marked
            # completed until its evidence is uniquely located.
            jobs.append(dict(index=i, item=flat(rel), chunk=None, fields=sorted(ATTRIBUTE_FIELDS)))
            continue
        item = flat(rel)
        item["variant_id"] = rel.get("variant_id")
        scope = scoped_chunk(row, item, c, spans, result.get("inventory"))
        if c.get("v1912_antecedent"):
            scope["condition_context"] = list(
                dict.fromkeys([*scope.get("condition_context", []), c["v1912_antecedent"]["quote"]])
            )
        # Eligibility is evaluated AFTER all fields are enumerated.
        applicable = set(ATTRIBUTE_FIELDS) - {"grade", "count", "variant_id"}
        if item["type"] == "labor":
            applicable |= {"grade", "count"}
        if item["type"] == "equipment":
            applicable.add("count")
        if item.get("variant_id") or re.search(r"\b(?:или|либо|вариант)\b", c["quote"], re.I):
            applicable.add("variant_id")
        jobs.append(dict(index=i, item=item, chunk=scope, fields=sorted(applicable)))
    return jobs


def apply(
    row: Record,
    result: Record,
    jobs: list[Record],
    proposals: dict[int, list[Record]],
    failures: set[int],
) -> Record:
    out = copy.deepcopy(result)
    audit = []
    for job in jobs:
        i = job["index"]
        if i in failures or job["chunk"] is None:
            audit.append(dict(index=i, status="incomplete"))
            continue
        current = out["relations"][i]
        c = job["chunk"]
        item = job["item"]
        # The selected norm column is authoritative. Generic scalar validation
        # must not overwrite exact norm values. Model can confirm, not mutate it.
        if c.get("v195_norm", {}).get("status") == "verified":
            audit.append(
                dict(index=i, status="verified_norm_column", proposals=proposals.get(i, []))
            )
            continue
        from nir_project._engine.source_measures import allowed_attribute

        fields = [
            p
            for p in proposals.get(i, [])
            if (
                p.get("field") in job["fields"] or str(p.get("field", "")).startswith("attributes.")
            )
            and allowed_attribute(item, c, p.get("field"))
        ]
        checked, accepted = check_proposals(item, c, fields)
        updated = apply_fields(current, checked)
        # variant groups need joint source evidence; preserve existing
        # alternatives, never infer a group from an arbitrary model label.
        try:
            validate([updated], row["text"])
        except (ValueError, TypeError, KeyError):
            audit.append(dict(index=i, status="invalid_proposal"))
            failures.add(i)
            continue
        out["relations"][i] = updated
        audit.append(
            dict(
                index=i,
                status="applied",
                accepted=accepted,
                changed=updated != current,
                rejected=len(fields) - len(accepted),
            )
        )
    out["v1912_attribute_audit"] = audit
    out.setdefault("stage_predictions", {})["v1912_attributes"] = copy.deepcopy(out["relations"])
    if failures:
        out["execution_status"] = "partial"
        out["status"] = "partial"
    return out


def review(
    v: RuntimeNamespace,
    runner: RuntimeNamespace,
    db: sqlite3.Connection,
    method: str,
    row: Record,
    model: str,
    send: Sender,
    result: Record,
) -> Record:
    if result is None or method == "B3" or result.get("execution_status") != "completed":
        return result
    row = v.method_input(row)
    jobs = jobs_for(row, v.segments(row), result)
    proposals, failures = {}, {j["index"] for j in jobs if j["chunk"] is None}
    for group in groups([j for j in jobs if j["chunk"] is not None], runner.MAX_BYTES):
        answers, missing = fetch(
            v, runner.bounded_request, db, method, row, model, send, group, runner.MAX_BYTES
        )
        proposals.update(answers)
        failures |= missing
    return apply(row, result, jobs, proposals, failures)
