"""Source-only separation of norm bases, resource grades and work measurements."""

from __future__ import annotations

import re

from nir_project.core.normalization import normalize_unit
from nir_project.data_io import Record


def repair(item: Record, chunk: Record) -> tuple[Record, list[Record]]:
    out = {}
    q = chunk["quote"]
    h = chunk.get("work_context") or ""
    h = re.sub(r"[\u00ad\u200b]\s*", "", h)
    relation = item.get("relation")
    attrs = item.get("attributes") or {}
    audit = []

    def put(k: str, v: object, e: str) -> None:
        out[k] = v
        audit.append(dict(field=k, after=v, evidence=e, status="scope_repaired"))

    # A compound unit in a norm row is the base, not the subsequent volume column.
    u = item.get("work_unit") or ""
    m = re.fullmatch(r"(\d+(?:[,.]\d+)?)\s*(.+)", u)
    if m and re.search(re.escape(m[1]) + r"\s*" + re.escape(m[2]) + r"\b", q, re.I):
        put("work_quantity", float(m[1].replace(",", ".")), q)
        put("work_unit", normalize_unit(m[2]), q)
    # Explicit norm heading supplies a base for material consumption and labor process schedules.
    m = re.search(
        "(?:потребность в материалах|график трудового процесса)\\s+на\\s+(\\d+(?:[,.]\\d+)?"
        ")\\s*(м[³3²2]|шт\\.?|т)\\b",
        h,
        re.I,
    )
    if m and (
        (relation == "requires_material" and "потребность" in m[0].lower())
        or (relation == "has_labor_norm" and "график" in m[0].lower())
    ):
        n = float(m[1].replace(",", "."))
        unit = normalize_unit(m[2])
        put("work_quantity", n, m[0])
        put("work_unit", unit, m[0])
        if relation == "has_labor_norm":
            put("per_quantity", n, m[0])
            put("per_unit", unit, m[0])
    # A norm base in a calculation row belongs to the resource denominator, not the work volume.
    if (
        relation == "has_labor_norm"
        and not m
        and re.search(
            r"\d+\s*(?:проем|шт\.?|т)\s+\d+(?:[,.]\d+)?\s+\d+[,.]\d+\s+\d+[,.]\d+\s+\d+[,.]\d+\s+\d+[,.]\d+\s*$",
            q,
            re.I,
        )
    ):
        put("work_quantity", None, q)
        put("work_unit", None, q)
    if (
        relation == "requires_material"
        and "brand" in attrs
        and str(attrs["brand"]).lower() in q.lower()
        and not re.search(r"\bмарка\s+работ", q, re.I)
    ):
        put("attributes.brand", None, q)
    if (
        re.search(r"односторонн\w+\s+расшивк", h, re.I)
        and re.search(r"кладк", item.get("work", ""), re.I)
        and re.search(r"перегород", item.get("work", ""), re.I)
    ):
        put("attributes.finish", "односторонняя расшивка швов", h)
    return out, audit
