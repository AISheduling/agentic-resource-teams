"""Bounded attribute-only pass; literal evidence, fixed relation identities."""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Callable, Collection
from typing import Any

from nir_project._engine.context_graph import scoped_chunk
from nir_project._engine.contracts import PromptRequest, RuntimeNamespace
from nir_project._engine.relation_validation import validate
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

FIELDS = {
    "grade",
    "count",
    "quantity",
    "unit",
    "per_quantity",
    "per_unit",
    "work_quantity",
    "work_unit",
    "conditions",
    "attributes",
}


def valid_reply(v: RuntimeNamespace, reply: Record | None, keys: Collection[str]) -> bool:
    if reply is None or reply.get("finish_reason") != "stop":
        return False
    try:
        obj = v.json_answer(reply)
        return isinstance(obj, dict) and all(
            isinstance(obj.get(k), list) and all(isinstance(x, dict) for x in obj[k]) for k in keys
        )
    except (ValueError, TypeError, KeyError, RecursionError):
        return False


def request_with_retry(
    v: RuntimeNamespace,
    request: PromptRequest,
    db: sqlite3.Connection,
    method: str,
    row: Record,
    phase: str,
    model: str,
    send: Sender,
    text: str,
    keys: Collection[str],
) -> Record | None:
    for suffix in ("", "_format_retry"):
        prompt = (
            text
            if not suffix
            else "Верни только полный JSON без markdown. Не обрывай ответ.\n" + text
        )
        reply = request(db, method, row, phase + suffix, model, send, prompt)
        if valid_reply(v, reply, keys):
            return reply
        if reply is None:
            return None
    return None


def flat(rel: Record) -> Record:
    w, r = rel["work"], rel["resource"]
    return dict(
        relation=rel["relation"],
        work=w["name"],
        name=r["name"],
        type=r["type"],
        attributes=w.get("attributes", {}),
        work_quantity=w.get("quantity"),
        work_unit=w.get("unit"),
        conditions=rel.get("conditions"),
        **{
            k: r.get(k) for k in FIELDS - {"attributes", "work_quantity", "work_unit", "conditions"}
        },
    )


def apply_fields(rel: Record, values: Record) -> Record:
    out = copy.deepcopy(rel)
    for k in FIELDS:
        target, key = (
            (out["work"], k.removeprefix("work_"))
            if k.startswith("work_") or k == "attributes"
            else (out, "conditions")
            if k == "conditions"
            else (out["resource"], k)
        )
        if key in target or k in values:
            target[key] = values.get(k, {} if k == "attributes" else None)
    return out


def check_proposals(
    item: Record, chunk: Record, proposals: list[Record]
) -> tuple[Any, list[Record]]:
    """Only accept independently validated values with literal field evidence."""
    candidate = copy.deepcopy(item)
    accepted = []
    sources = [
        chunk["quote"],
        chunk.get("work_context") or "",
        *chunk.get("condition_context", []),
        *chunk.get("table_header_context", []),
    ]
    for p in proposals:
        field = p.get("field")
        quote = p.get("evidence")
        value = p.get("value")
        if (
            not isinstance(field, str)
            or not isinstance(quote, str)
            or not quote.strip()
            or not any(quote in s for s in sources)
        ):
            continue
        trial = copy.deepcopy(candidate)
        if field.startswith("attributes."):
            key = field.split(".", 1)[1]
            trial.setdefault("attributes", {})[key] = value
        elif field in FIELDS - {"attributes"}:
            trial[field] = value
        else:
            continue
        checked, audit = validate(trial, chunk)
        actual = (
            checked.get("attributes", {}).get(key)
            if field.startswith("attributes.")
            else checked.get(field)
        )
        if (
            actual == value
            and value is not None
            and any(
                a["field"] == field
                and a.get("after") == value
                and a.get("status") not in ("ambiguous", "unconfirmed")
                and isinstance(a.get("evidence"), (str, list))
                and quote in str(a["evidence"])
                for a in audit
            )
        ):
            candidate = trial
            accepted.append(dict(field=field, value=value, evidence=quote))
    return candidate, accepted


def install(v: RuntimeNamespace, runner: RuntimeNamespace, p: RuntimeNamespace) -> None:
    original: Callable[..., Record | None] = runner.bounded_request

    def bounded(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        keys = next(
            (
                k
                for prefix, k in [
                    ("inventory", ("works", "resources", "links")),
                    ("primary", ("items",)),
                    ("review", ("add", "update", "drop", "flag")),
                ]
                if phase.startswith(prefix)
            ),
            None,
        )
        if keys is None:
            return original(db, method, row, phase, model, send, text)
        return request_with_retry(v, original, db, method, row, phase, model, send, text, keys)

    runner.bounded_request = bounded
    old: Callable[..., Record | None] = p.run_one

    def run(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old(db, method, row, model, send)
        if (
            not getattr(v, "_v188_targeted", False)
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
            result["relations"][i] = apply_fields(rel, item)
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
            payload = dict(
                relation=item,
                fields=fields,
                quote=chunk["quote"],
                context=chunk.get("condition_context", []),
                headers=chunk.get("table_header_context", []),
            )
            text = (
                "Извлеки только атрибуты фиксированной связи. Не меняй работу или ресурс. "
                "Для каждого поля верни дословную цитату. Не угадывай. JSON: "
                '{"items":[{"field":"work_unit","value":"м3","evidence":"цитата"}]}\n'
                + json.dumps(payload, ensure_ascii=False)
            )
            if len(text.encode()) > runner.MAX_BYTES:
                pending = True
                continue
            reply = request_with_retry(
                v, original, db, method, row, f"attributes_{i}", model, send, text, ("items",)
            )
            if reply is None:
                pending = True
                continue
            candidate, accepted = check_proposals(item, chunk, v.json_answer(reply)["items"])
            result["relations"][i] = apply_fields(rel, candidate)
            audit.append(dict(index=i, accepted=accepted, before=item, after=candidate))
        result["attribute_review_audit"] = audit
        result["stage_predictions"]["targeted_attributes"] = copy.deepcopy(result["relations"])
        if pending:
            result["execution_status"] = "partial"
            result["status"] = "partial"
        return result

    p.run_one = run
