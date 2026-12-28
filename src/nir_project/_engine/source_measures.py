"""Role-aware measurement validation for already grounded relations."""

from __future__ import annotations

import copy
import re

from nir_project._engine.table_frames import number
from nir_project.core.normalization import normalize_unit
from nir_project.core.schema import validate
from nir_project.data_io import Record

MULTIPLIER = re.compile(r"^(\d+(?:[,.]\d+)?)\s*(шт\.?|штук|т|м[²³23]?|проем\w*|проём\w*)$", re.I)
CONTAINER = re.compile(r"\b(?:(до|по)\s*)?(\d+)\s*(шт\.?|штук)\s+на\s+поддон\w*", re.I)


def fix(row: Record, c: Record, r: Record) -> Record:
    """Keep distinct physical meanings. An explicit project volume is
    retained as provenance, not substituted for a norm measurement.
    """
    if c.get("v195_norm"):
        d = c["v195_norm"]
        if d.get("status") != "verified":
            return r
        from nir_project._engine.norm_recovery import resource_matches, work_matches

        if not work_matches(r["work"], d) or not resource_matches(r["resource"], c):
            return r
        out = copy.deepcopy(r)
        # The declaration qualifies the selected code, not automatically a
        # separate resource-row condition. Preserve the full applicability in
        # source provenance; only literal row-level conditions go in conditions.
        from nir_project.core.normalization import name_form

        qualifier = d.get("work_conditions")
        if qualifier:
            out["norm_applicability"] = {
                "condition": qualifier,
                "code": d["code"],
                "source": d.get("variant_source"),
            }
            if name_form(out.get("conditions") or "") == name_form(qualifier) and name_form(
                qualifier
            ) not in name_form(c["quote"]):
                out["conditions"] = None
            elif not out.get("conditions") and name_form(qualifier) in name_form(c["quote"]):
                out["conditions"] = qualifier
        for field in ("quantity", "unit", "per_quantity", "per_unit"):
            if field in d:
                out["resource"][field] = d[field]
        if d.get("value") in ("П", "п"):
            out["resource"]["quantity"] = None
        out["work"]["attributes"]["norm_code"] = d["code"]
        out["work"]["attributes"].update(d.get("work_attributes", {}))
        out["work"]["quantity"] = d["per_quantity"]
        out["work"]["unit"] = d["per_unit"]
        validate([out], row["text"])
        return out
    out = copy.deepcopy(r)
    w, res = out["work"], out["resource"]
    q = c["quote"]
    if c["kind"] == "labor_norm":
        content = c["content"]
        cells = content.get("cells", {})
        missing = content.get("incomplete_columns", [])
        # Existing total-cost column plus an actual project work-volume column
        # are not the base of a resource requirement.
        project = number(cells.get("work_quantity")) if "work_quantity" not in missing else None
        unit = cells.get("unit")
        if (
            project is not None
            and w.get("quantity") == project
            and ("labor_cost_person_hour" in cells or "time_norm" in cells)
        ):
            w["source_work_volume"] = {
                "value": project,
                "unit_basis": unit,
                "column": "work_quantity",
            }
            w["quantity"] = w["unit"] = None
        # e.g. '1000 шт' denotes number 1000 and unit pieces, not 1000×1000.
        if isinstance(unit, str) and (m := MULTIPLIER.fullmatch(unit.strip())):
            n = float(m[1].replace(",", "."))
            if (
                w.get("quantity") == n
                and isinstance(w.get("unit"), str)
                and MULTIPLIER.fullmatch(w["unit"])
            ):
                w["unit"] = normalize_unit(m[2])
        # A local capacity/packing condition belongs to transport equipment.
        if res["type"] == "equipment" and w["name"].startswith(
            ("подача ", "доставка ", "перемещение ")
        ):
            op = cells.get("operation", "")
            m = CONTAINER.search(op)
            if m and not out.get("conditions"):
                out["conditions"] = ("до " if m[1] == "до" else "") + m[2] + " шт. на поддоне"
    # Design load legends describe loaded objects, not amount of consumption.
    if (
        re.search(r"масса\s+(?:пакета|ящика|рабочего)", q, re.I)
        and re.search(r"схема\s+размещения\s+нагруз", q, re.I)
        and res.get("quantity") is not None
        and res.get("unit") in {"кг", "т"}
    ):
        res["source_load_measurement"] = {
            "quantity": res["quantity"],
            "unit": res["unit"],
            "quote": q,
        }
        res["quantity"] = res["unit"] = None
    # Literals with an explicit grade and singular performer in their own
    # active clause, not other workers mentioned in the same paragraph.
    if res["type"] == "labor" and res.get("grade") is not None and res.get("count") is None:
        from nir_project._engine.role_recovery import local_proof, operation_match, resource_same

        hits = [
            f
            for f in local_proof(row, c)
            if f["resource"].get("grade") == res["grade"]
            and f["resource"].get("count") == 1
            and resource_same(res, f["resource"])
            and operation_match(w["name"], f["work"]["name"])
        ]
        if len(hits) == 1:
            res["count"] = 1
    try:
        validate([out], row["text"])
    except (ValueError, TypeError, KeyError):
        return r
    return out


def allowed_attribute(item: Record, chunk: Record, field: str | None) -> bool:
    # A generic checker cannot move project volume / performer code back into
    # fields deliberately separated above. Explicit norm columns are handled
    # independently by the selected-column validator.
    if field in {"work_quantity", "work_unit"} and chunk["kind"] == "labor_norm":
        return False
    return not (
        field == "count"
        and item["type"] == "labor"
        and re.search(r"\b[КK]\s*[-–]\s*\d", chunk["quote"])
        and not re.search(r"\d\s*чел", chunk["quote"], re.I)
    )
