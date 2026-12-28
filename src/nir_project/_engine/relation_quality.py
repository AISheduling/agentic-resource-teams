"""Shared source-grounded graph repair. No reference labels or metric access."""

from __future__ import annotations

import copy
import re
import sqlite3
from collections.abc import Callable
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.baseline.gateway import Sender
from nir_project.core.canonical_naming import excluded_role, work_parts
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.core.schema import validate
from nir_project.core.table_roles import row_uid
from nir_project.data_io import Record
from nir_project.evaluation.metrics import freeze, key


def clean_source(s: str) -> str:
    return name_form(re.sub(r"[\xad\u00ad\u200b]+\s*", "", s))


# These are morphology/orthography, not a synonym or work-family match.
FORMS = {
    "арматурные сетки": "арматурная сетка",
    "арматурные стержни": "арматурный стержень",
    "сборные железобетонные перемычки": "сборная железобетонная перемычка",
    "брусковые железобетонные перемычки": "брусковая железобетонная перемычка",
    "камни керамические": "керамический камень",
    "керамические камни": "керамический камень",
    "раствор кладочный": "кладочный раствор",
    "раствор цементный": "раствор цементный",
}


def row_operation(c: Record) -> str | None:
    cells = c["content"].get("cells", {})
    if "operation" in c["content"].get("incomplete_columns", []):
        return None
    operation = clean_source(cells.get("operation", ""))
    if not operation:
        return None
    if operation.startswith("то же"):
        prior = clean_source((c.get("prior_operation") or {}).get("text", ""))
        if not re.match(r"^подача\b", prior):
            return None
        cargo = re.split(r"\s+(?:до|по|при|на поддон\w*)\b", operation[5:].strip(), maxsplit=1)[0]
        return "подача " + cargo if cargo and re.search(r"[а-я]{3}", cargo) else None
    # A named alignment/check already denotes quality control; an appended
    # unqualified 'проверка качества' is not another work. Keep the full
    # operation in metadata; only remove explicit measuring-tool modifiers.
    if re.match(r"^выверка\b", operation):
        operation = re.sub(r"\s+и проверка качества$", "", operation)
        operation = re.sub(r"\s+по (?:отвесу|уровню|нивелиру)$", "", operation)
    # Strip method/conditions only; preserve operation object and its qualifiers.
    label: str = work_parts(operation, None, False, operation)["canonical_name"]
    return label


def main_scope(
    v: RuntimeNamespace, row: Record, original: Callable[[Record], str | None] | None = None
) -> str | None:
    old = (original or v.main_context)(row)
    if old:
        return old
    ctx = row.get("context") or ""
    # Russian oblique-case construction titles in resource-table captions.
    m = re.search(
        r"\bвозведени[еяию]\s+типового\s+этажа\s+секци(?:й|и)\s*№?\s*([0-9]+(?:\s*,\s*[0-9]+)*)",
        ctx,
        re.I,
    )
    if m:
        return "возведение типового этажа секций " + ", ".join(re.findall(r"\d+", m[1]))
    return None


def list_parent(row: Record, c: Record, main: str | None) -> str | None:
    q = c["quote"]
    # An explicit process heading, not merely a list of unrelated activities.
    if not re.search(
        r"процесс\s+[^:]{0,85}кладк\w*\s+состоит\s+из\s+следующих\s+операций\s*:", q, re.I
    ):
        return None
    if main and main.startswith("кладка ") and match_words("кладка", q):
        return main
    return None


def rename_work(r: Record, name: str) -> None:
    w = r["work"]
    if name == w["name"]:
        return
    w.setdefault("operation_detail", w["name"])
    if not w.get("operation_detail"):
        w["operation_detail"] = w["name"]
    w["name"] = w["canonical_name"] = name
    w["action"], _, w["object"] = name.partition(" ")


def source_exclusion(r: Record, c: Record) -> str | None:
    s, w = r["resource"], r["work"]["name"]
    name: str = s["name"]
    typ = s["type"]
    q = c["quote"]
    cells = c["content"].get("cells", {}) if isinstance(c["content"], dict) else {}
    # The cited standards themselves are not a consumable material.
    if typ == "material" and re.match(r"^(?:снип|сп\s+\d|гост|ту\s+\d)\b", name, re.I):
        return "regulatory_reference_not_material"
    if (
        typ == "equipment"
        and re.fullmatch(r"ложк[аи]", name)
        and re.search(r'способом\s+["«]?вполуприсык["»]?\s+ложками', q, re.I)
    ):
        return "brick_orientation_not_tool"
    if cells and c["kind"] == "labor_norm" and typ == "material":
        unit = re.sub(r"^\d+\s*", "", cells.get("unit", "")).strip()
        if (
            unit
            and name_form(unit) == name_form(name)
            and not match_words(name, cells.get("operation", ""))
        ):
            return "work_measure_not_material"
    return excluded_role(w, name, typ, q)


def identity_label(r: Record, c: Record) -> str:
    # A procurement/equipment-list row may identify a particular commercial
    # model or material class. Preserve that information as an identity, not
    # as a new quantitative attribute. Never turn an OCR glyph into diameter.
    s = r["resource"]
    name: str = s["name"]
    cells = c["content"].get("cells", {}) if isinstance(c["content"], dict) else {}
    if c["kind"] == "materials" and s["type"] == "material":
        brand = cells.get("brand", "")
        if "brand" in c["content"].get("incomplete_columns", []):
            return name
        m = re.fullmatch(r"([МMDДВBF])\s*[-–]?\s*(\d+(?:[.,]\d+)?)", brand.strip(), re.I)
        if m:
            # Product-class code, not a document reference.
            name = re.sub(r"\bблоки газобетонные\b", "блок газобетонный", name)
            if not re.search(
                r"\b" + re.escape(m[1]) + r"\s*[-–]?\s*" + re.escape(m[2]) + r"\b", name, re.I
            ):
                name += " " + m[1] + m[2]
    elif c["kind"] == "equipment" and s["type"] == "equipment":
        if "model" in c["content"].get("incomplete_columns", []):
            return name
        model = cells.get("model", "").strip()
        m = re.match(r"^([А-ЯA-Z0-9]{1,8}-[0-9][0-9.,/А-ЯA-Z-]*)(?:\s|$)", model)
        if m and m[1].casefold() not in name.casefold():
            name += " " + m[1]
    return name


def relation_signature(r: Record) -> tuple[tuple[Any, ...], Any, Any, Any, Any, Any, Any | None]:
    # Full strict key and evidence identity. Different grades, quantities,
    # conditions, physical specifications or norm components cannot collapse.
    s = r["resource"]
    return (
        key(r, True),
        r.get("table_row_uid") or r["quote"],
        freeze(r.get("norm_component")),
        freeze(s.get("brand")),
        freeze(s.get("model")),
        freeze(s.get("technical_characteristics")),
        r.get("variant_id"),
    )


def improve(
    v: RuntimeNamespace, row: Record, result: Record, method: str, recover: bool = True
) -> Record:
    out = copy.deepcopy(result)
    if not out or method == "B3":
        return out
    chunks = v.segments(row)
    byquote: dict[str, list[Record]] = {}
    for c in chunks:
        byquote.setdefault(c["quote"], []).append(c)
    main = main_scope(v, row)
    original = out["relations"]
    audit = []
    kept = []
    seen = set()
    # Don't invalidate logical expression indices: alternatives are reconciled
    # again by upstream for fresh runs, but archived complex groups stay intact.
    if out.get("alternative_expressions"):
        return out

    def accept(r: Record) -> None:
        if r.get("variant_id") or r.get("alternative_logic"):
            kept.append(r)
            return
        matches = byquote.get(r["quote"], [])
        if len(matches) == 1:
            named = identity_label(r, matches[0])
            if named != r["resource"]["name"]:
                before = copy.deepcopy(r)
                r["resource"]["name"] = r["resource"]["canonical_name"] = named
                try:
                    validate([r], row["text"])
                except (ValueError, KeyError, TypeError):
                    r = before
                else:
                    audit.append(dict(decision="explicit_catalog_identity", before=before, after=r))
        signature = relation_signature(r)
        if signature in seen:
            audit.append(dict(decision="duplicate_same_evidence_and_attributes", relation=r))
            return
        seen.add(signature)
        kept.append(r)

    for old in original:
        r = copy.deepcopy(old)
        matches = byquote.get(r["quote"], [])
        if len(matches) != 1 or r.get("variant_id") or r.get("alternative_logic"):
            accept(r)
            continue
        c = matches[0]
        s = r["resource"]
        w = r["work"]
        typ = s["type"]
        exclude = source_exclusion(r, c)
        if exclude:
            audit.append(dict(decision="excluded_source_role", reason=exclude, relation=r))
            continue
        if c["kind"] in ("labor_norm", "labor_graph"):
            op = row_operation(c)
            # The performer/norm column describes the whole named row, not
            # separate sub-actions. Preserve complete row names for other
            # resources only when their current work is a local operation.
            local = c["content"]["cells"].get("operation", "")
            if op and (
                typ in ("norm", "labor")
                or match_words(w["name"], local)
                or (op.startswith("монтаж ") and w["name"].startswith("монтаж "))
            ):
                rename_work(r, op)
        elif c["kind"] == "prose":
            parent = list_parent(row, c, main)
            if (
                parent
                and typ in ("material", "equipment")
                and not re.search(r"контрол|провер|демонтаж|перемыч|армировани|сетк", w["name"])
                and match_words(s["name"], c["quote"])
            ):
                # The enumerated step is retained in operation metadata.
                rename_work(r, parent)
                w["parent_work"] = parent
        if typ == "material":
            candidate = FORMS.get(s["name"])
            if candidate and match_words(candidate, c["quote"]):
                s["name"] = s["canonical_name"] = candidate
            if s["name"] == "раствор" and re.search(
                r"кладочн\w*\s+раствор|раствор\w*\s+кладочн", c["quote"], re.I
            ):
                s["name"] = s["canonical_name"] = "кладочный раствор"
        # No attribute value is changed by graph repair.
        try:
            validate([r], row["text"])
        except (ValueError, TypeError, KeyError):
            r = old
        if r != old:
            audit.append(dict(decision="source_scope_or_morphology", before=old, after=r))
        accept(r)
    if recover and main:
        for c in chunks:
            typ = (
                "material"
                if c["kind"] in ("materials", "materials_per_m3")
                else "equipment"
                if c["kind"] == "equipment"
                else None
            )
            if not typ:
                continue
            cells = c["content"].get("cells", {})
            label = cells.get(typ)
            if not label or typ in c["content"].get("incomplete_columns", []):
                continue
            uid = row_uid(row, c)
            if any(r.get("table_row_uid") == uid and r["resource"]["type"] == typ for r in kept):
                continue
            # A resource cell + verified work title establish the pair. Reuse
            # the normal parser so numeric values and quotation stay validated.
            if not v.entity_supported(row, dict(name=main), "work", c):
                continue
            import json

            candidate_item = dict(work=main, name=label, type=typ, span=c["span"])
            rec = v.parse(
                row,
                dict(
                    raw=json.dumps({"items": [candidate_item]}, ensure_ascii=False),
                    finish_reason="stop",
                ),
                method,
            )
            for r in rec["relations"]:
                audit.append(dict(decision="complete_explicit_table_resource_row", relation=r))
                accept(r)
    out["relations"] = kept
    if kept and out.get("status") == "invalid_response":
        # A deterministic, independently sourced table relation is usable,
        # but the failed model response and execution status remain audited.
        out["prior_semantic_status"] = "invalid_response"
        out["semantic_status"] = "partial"
        out["status"] = "partial"
        out["valid_empty"] = False
    out["relation_quality_audit"] = audit
    if original and not kept:
        out["semantic_status"] = "partial"
        out["status"] = "partial"
        out["valid_empty"] = False
    out.setdefault("stage_predictions", {})["relation_quality"] = copy.deepcopy(kept)
    return out


def install(v: RuntimeNamespace, p: RuntimeNamespace) -> None:
    original_scope = v.main_context
    v.main_context = lambda row: main_scope(v, row, original_scope)
    old: Callable[..., Record | None] = p.run_one

    def run(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old(db, method, row, model, send)
        if result is None or method == "B3":
            return result
        return improve(v, v.method_input(row), result, method)

    p.run_one = run
