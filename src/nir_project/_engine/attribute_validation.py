"""Bounded attribute-only pass; literal evidence, fixed relation identities."""

from __future__ import annotations

import copy
import json
import re
import sqlite3
from collections.abc import Callable, Collection
from typing import Any

from nir_project._engine.context_graph import scoped_chunk as scoped_chunk
from nir_project._engine.contracts import PromptRequest, RuntimeNamespace
from nir_project._engine.relation_validation import validate as validate
from nir_project.baseline.gateway import Sender
from nir_project.core.grounding import match_words
from nir_project.core.schema import validate as validate_relation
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
        try:
            checked, audit = validate(trial, chunk)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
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


def needs_call(item: Record, chunk: Record, decisions: list[Record]) -> bool:
    # Keep conflicting or missing supported fields, numerical evidence and conditions.
    if any(
        a.get("status") in ("ambiguous", "contradicted", "unconfirmed", "replaced_by_supported")
        or a.get("after") is not None
        and a.get("before") != a.get("after")
        for a in decisions
    ):
        return True
    # Retain a call for a technical attribute in the explicit work heading.
    heading = chunk.get("work_context") or ""
    if item.get("work") and not match_words(item["work"], heading):
        heading = ""
    text = " ".join([chunk["quote"], heading, *chunk.get("condition_context", [])])
    if re.search(
        "\\b(?:при|если|когда|после|перед|только|кроме|долж\\w*|необходим\\w*|допуска\\w*|в"
        " случае|в услови\\w*|для температур\\w*|не менее|не "
        "более)\\b",
        text,
        re.I,
    ):
        return True
    if chunk["kind"] == "labor_norm":
        return True
    if chunk["kind"] != "prose":
        return bool(chunk["content"].get("partial") or chunk.get("condition_context"))
    return bool(
        re.search(
            r"\d[.,]?\d*\s*(?:м[²³23]?|т|кг|шт|разр\w*|чел|см|мм|%|°)\b|армирован|толщин|про[её]м|отделк|штукатур|расшив|объ[её]м|расход|разряд|бригада|звено|диаметр|марка|модель|прочност|грузоподъем|грузоподъём|нагрузк|производительност|(?:^|\s)Ø|мпа|гост|температур",
            text,
            re.I,
        )
    )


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
            updated = apply_fields(rel, candidate)
            try:
                validate_relation([updated], source["text"])
            except (ValueError, TypeError, KeyError):
                audit.append(dict(index=i, rejected="invalid_attribute_proposal"))
                continue
            result["relations"][i] = updated
            audit.append(dict(index=i, accepted=accepted, before=item, after=candidate))
        result["attribute_review_audit"] = audit
        result["stage_predictions"]["targeted_attributes"] = copy.deepcopy(result["relations"])
        if pending:
            result["execution_status"] = "partial"
            result["status"] = "partial"
        return result

    p.run_one = run
