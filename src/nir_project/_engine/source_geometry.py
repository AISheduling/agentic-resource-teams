"""Source-only structured evidence; no annotation or evaluator dependencies."""

from __future__ import annotations

import copy
import re
from pathlib import Path

from nir_project.core import pdf_layout as layout
from nir_project.core.schema import validate
from nir_project.data_io import Record, prediction_record

SNAPSHOT = Path("data/prepared/pdf_layout.json")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
BASE = re.compile(r"(?:(\d+(?:[.,]\d+)?)\s+)?(м[23²³]?|т|шт\.?|км|кг)")


def norm_number(text: str) -> None | float:
    return (
        float(text.replace(",", "."))
        if NUMBER.fullmatch(text) and float(text.replace(",", ".")) > 0
        else None
    )


def unit(text: str) -> str:
    return text.replace("м2", "м²").replace("м3", "м³")


def base(text: str | None) -> tuple[float | None, str | None]:
    m = BASE.fullmatch(text or "")
    return (norm_number(m[1]) if m[1] else 1, unit(m[2])) if m else (None, None)


def activate() -> None:
    layout.SNAPSHOT = SNAPSHOT
    layout.snapshot.cache_clear()


def enrich(row: Record, chunks: list[Record]) -> list[Record]:
    loc = row.get("text_locator")
    if not loc:
        return chunks
    src = layout.snapshot()["pages"].get(f"{loc['doc_id']}:{loc['page']}", {})
    for c in chunks:
        if c["kind"] == "unclassified" and loc["doc_id"] in {"SRC.PROFSTD_MASON", "SRC.TK_OUTER_3"}:
            c["kind"] = "prose"
            c["content"] = c["quote"]
            continue
        if c["kind"] == "header":
            c["kind"] = "non_assertion"
            continue
        if c["kind"] != "gesn_norm":
            continue
        a, b = loc["start"] + c["start"], loc["start"] + c["end"]
        rows = [
            r for r in src["rows"] if r["kind"] == "gesn_norm" and r["start"] <= a < b <= r["end"]
        ]
        if len(rows) != 1:
            continue
        r = rows[0]
        content = c["content"]
        vals = content["cells"]
        code = row.get("target_norm_code")
        key = "norm_" + str(code)
        # Keep raw columns but explicitly associate only the requested norm.
        content["norm_selection"] = {
            "code": code,
            "title": r.get("norm_title"),
            "variant": r.get("norm_variants", {}).get(code),
            "base": r.get("norm_base"),
            "value": vals.get(key) if key in r["norm_headers"] else None,
            "header_locator": r["norm_headers"].get(key),
            "status": "verified_column" if key in r["norm_headers"] else "unresolved_column",
        }
        # Unselected alternatives are not quantities of the requested norm.
        content["cells"] = {
            k: v for k, v in vals.items() if k in {"resource_code", "resource_name", "unit", key}
        }
    return chunks


def norm_relations(row: Record, chunks: list[Record]) -> list[Record]:
    result = []
    for c in chunks:
        if c["kind"] != "gesn_norm":
            continue
        content = c["content"]
        d = content["cells"]
        sel = content.get("norm_selection", {})
        if sel.get("status") != "verified_column" or not sel.get("title") or not sel.get("variant"):
            continue
        if not {"resource_name", "unit", "resource_code"} <= d.keys():
            continue
        if set(content.get("incomplete_columns", [])) & {
            "resource_name",
            "unit",
            "resource_code",
            "norm_" + str(sel.get("code")),
        }:
            continue
        raw = sel.get("value")
        if not raw:
            continue
        q = norm_number(raw)
        if q is None and raw not in ("П", "п"):
            continue
        per, per_unit = base(sel.get("base"))
        u = unit(d["unit"])
        if u == "чел.-ч":
            typ, relation = "norm", "has_labor_norm"
        elif u == "маш.-ч":
            typ, relation = "equipment", "requires_equipment"
        elif re.fullmatch(r"\d+(?:\.\d+)+(?:-\d+)?", d["resource_code"]):
            typ, relation = "material", "requires_material"
        else:
            continue
        work = sel["title"].strip(" ,.;") + " — " + sel["variant"].strip(" ,.;")
        name = layout.clean(d["resource_name"])
        avg_grade = re.fullmatch(r"Средний разряд работы\s+(\d+(?:[.,]\d+)?)", name, re.I)
        period = re.search(r"\bпри\s+.+", sel["variant"], re.I)
        if avg_grade and typ == "norm":
            name = "затраты труда рабочих"
        r = {
            "work": {"name": work, "attributes": {}, "quantity": None, "unit": None},
            "resource": {
                "name": name,
                "type": typ,
                "grade": None,
                "count": None,
                "quantity": q,
                "unit": u,
                "per_quantity": per,
                "per_unit": per_unit,
            },
            "relation": relation,
            "quote": c["quote"],
            "conditions": period[0] if period else None,
            "variant_id": None,
            "norm_source": {
                "code": sel["code"],
                "resource_code": d["resource_code"],
                "header": sel["header_locator"],
                "raw_value": raw,
            },
        }
        if avg_grade and typ == "norm":
            r["resource"]["average_grade"] = float(avg_grade[1].replace(",", "."))
        validate([r], row["text"])
        result.append(r)
    return result


def quality_period(row: Record, result: Record, chunks: list[Record]) -> Record:
    # Only for a known quality-control row, and only if a fully specified
    # period and the identified actor/tool are in that same row.
    from nir_project.core.grounding import match_words

    if not result:
        return result
    out = copy.deepcopy(result)
    audit = []
    kept = []
    dropped = []
    for r in out["relations"]:
        kept.append(r)
        candidates = [
            c for c in chunks if c["kind"] == "quality_control" and c["quote"] == r["quote"]
        ]
        if len(candidates) != 1:
            continue
        c = candidates[0]["content"]
        d = c["cells"]
        control = bool(re.search(r"контрол|провер|измер|осмотр", r["work"]["name"], re.I))
        if (
            control
            and r["resource"]["type"] == "material"
            and not r.get("variant_id")
            and not r.get("alternative_logic")
            and not out.get("alternative_expressions")
            and d.get("parameter")
            and d.get("method_and_tools")
            and not set(c.get("incomplete_columns", [])) & {"parameter", "method_and_tools"}
            and match_words(r["resource"]["name"], d["parameter"])
            and not match_words(r["resource"]["name"], d["method_and_tools"])
        ):
            kept.pop()
            dropped.append(
                {
                    "quote": r["quote"],
                    "reason": "inspection_object_not_consumed_material",
                    "relation": r,
                }
            )
            continue
        if r.get("conditions") or r["resource"]["type"] not in ("labor", "equipment"):
            continue
        role = "performers" if r["resource"]["type"] == "labor" else "method_and_tools"
        if set(c.get("incomplete_columns", [])) & {role, "period", "operation", "parameter"}:
            continue
        if not d.get("period") or not d.get(role) or not d.get("parameter"):
            continue
        if not match_words(r["resource"]["name"], d[role]):
            continue
        if not re.search(r"контрол|провер|измер|осмотр", r["work"]["name"], re.I):
            continue
        r["conditions"] = d["period"]
        audit.append({"quote": r["quote"], "period": d["period"]})
    if audit or dropped:
        validate(kept, row["text"])
        out["relations"] = kept
        out["v194_period_audit"] = audit
        out["v194_object_audit"] = dropped
        if dropped and not kept:
            out["status"] = "partial"
            out["semantic_status"] = "partial"
            out["valid_empty"] = False
    return out


def b3(row: Record, chunks: list[Record], old: Record) -> Record:
    if not any(c["kind"] == "gesn_norm" for c in chunks):
        return old
    rels = norm_relations(row, chunks)
    # Retain earlier prose predictions; GESN table cells use the selected column only.
    table_quotes = {c["quote"] for c in chunks if c["kind"] == "gesn_norm"}
    rels = [
        r
        for r in old["relations"]
        if not any(r["quote"] in q or q in r["quote"] for q in table_quotes)
    ] + rels
    validate(rels, row["text"])
    old.update(prediction_record(row, rels))
    old["rule_version"] = "v194-source"
    old["status"] = "ok" if rels else "empty"
    if not rels and any(
        c["content"].get("norm_selection", {}).get("status") != "verified_column"
        for c in chunks
        if c["kind"] == "gesn_norm"
    ):
        old["status"] = "partial"
        old["execution_status"] = "partial"
    return old
