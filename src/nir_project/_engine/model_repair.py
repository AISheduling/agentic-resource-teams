"""Conservative source-evidence repairs of actual model edges.

No reference annotation, evaluation, B3 prediction file or new relation is
consulted. A verified row may correct fields of an existing model edge, not
turn a missing model reply into a prediction.
"""

from __future__ import annotations

import copy
import re

from nir_project._engine.norm_details import split_work
from nir_project._engine.norm_geometry import crew_scope, same_entity
from nir_project._engine.operation_frames import compatible, sources
from nir_project._engine.source_contract import norm_matches
from nir_project._engine.table_frames import number, operation, work_fields
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.core.schema import validate
from nir_project.data_io import Record


def canonical_work(name: str) -> str:
    """Orthographic and grammatical reordering of the same masonry object."""
    n = name_form(name)
    m = re.fullmatch(
        r"кладка стен ((?:кирпичных|наружных|внутренних)(?:\s+(?:кирпичных|наружных|внутренних))*)",
        n,
    )
    if m:
        adjectives = m[1].split()
        if len(set(adjectives)) == len(adjectives) and not {"наружных", "внутренних"} <= set(
            adjectives
        ):
            return (
                "кладка " + " ".join(sorted(adjectives, key=lambda x: x == "кирпичных")) + " стен"
            )
    m = re.fullmatch(r"кладка (кирпичных) (наружных|внутренних) стен", n)
    if m:
        return "кладка " + m[2] + " " + m[1] + " стен"
    if n == "кладка перегородок из кирпича":
        return "кладка кирпичных перегородок"
    return name


def verified_work(chunk: Record) -> str | None:
    if not chunk.get("v199_source_layout"):
        return None
    d = chunk["content"]
    cells = d["cells"]
    context = d.get("operation_context")
    if chunk["kind"] == "material" and isinstance(context, dict):
        return context.get("quote")
    if chunk["kind"] == "equipment":
        purpose: str | None = cells.get("purpose")
        return purpose
    if chunk["kind"] == "labor_norm":
        operation_label: str | None = cells.get("operation")
        return operation_label
    return None


def source_support(element: Record, kind: str | None, chunk: Record) -> bool:
    if not chunk.get("v199_source_layout"):
        return False
    label = element.get("name")
    if not isinstance(label, str) or not label.strip():
        return False
    if kind == "work":
        literal = verified_work(chunk)
        if not literal:
            return False
        normalized = work_fields(literal)
        split_label = split_work(literal)[0]
        return bool(
            same_entity(label, split_label)
            or same_entity(label, literal)
            or (normalized and same_entity(label, normalized[0]))
            or (operation(literal) and same_entity(label, operation(literal)))
        )
    if kind not in {"equipment", "material"} or chunk["kind"] != kind:
        return False
    content = chunk["content"]
    cells = content["cells"]
    raw = cells.get(kind)
    if kind in content.get("incomplete_columns", []) or not raw:
        return False
    if same_entity(label, raw):
        return True
    # Prior postprocessing retains the verified original cell alongside
    # the shorter display name. Accept only the same prefix of that cell.
    full = element.get("full_name") or element.get("original_name")
    return bool(
        isinstance(full, str)
        and same_entity(full, raw)
        and name_form(raw).startswith(name_form(label) + " ")
    )


def set_if_known(obj: Record, k: str, value: object) -> None:
    if value is not None:
        obj[k] = value


def exact_crew(row: Record, chunk: Record, r: Record) -> None:
    scope = crew_scope(row)
    if not scope or r["resource"]["type"] != "labor":
        return
    q = chunk["quote"]
    # A crew roster means an explicit grade/count list, not a verb sentence.
    pat = (
        r"([а-яё-]+)\s+(\d+)\s*(?:-го\s*)?разряд\w*\s*"
        r"(?:[-–—]\s*|\([^)]*\)\s*[—–-]\s*)(\d+)\s*(?:чел\.?)?"
    )
    found = list(re.finditer(pat, q, re.I))
    if not found or re.sub(pat, "", q, flags=re.I).strip(" .;,"):
        return
    res = r["resource"]
    name = name_form(res["name"])
    values = [
        (int(m[2]), int(m[3]))
        for m in found
        if name_form(m[1]) == name and (res.get("grade") is None or res["grade"] == int(m[2]))
    ]
    if len(values) != 1:
        return
    g, count = values[0]
    r["work"].update(name=scope, quantity=None, unit=None)
    # Crew scope describes an entire project stage, not wall thickness.
    r["work"]["attributes"] = {}
    res.update(grade=g, count=count)


def table_fields(c: Record, r: Record) -> None:
    if not c.get("v199_source_layout"):
        return
    d = c["content"]
    cells = d["cells"]
    kind = c["kind"]
    res = r["resource"]
    work = r["work"]
    literal = verified_work(c)
    if kind in ("equipment", "material") and res["type"] == kind and literal:
        if not source_support(work, "work", c) or not source_support(res, kind, c):
            return
        missing = set(d.get("incomplete_columns", []))
        qty = number(cells.get("quantity")) if "quantity" not in missing else None
        if kind == "equipment":
            if qty and qty.is_integer():
                res["count"] = int(qty)
        elif kind == "material":
            # Row quantity, not length/model number or the source work volume.
            set_if_known(res, "quantity", qty)
            if "unit" not in missing:
                set_if_known(res, "unit", normalize_unit(cells.get("unit")))
            set_if_known(res, "per_quantity", d.get("base_quantity"))
            set_if_known(res, "per_unit", d.get("base_unit"))
            set_if_known(work, "quantity", d.get("base_quantity"))
            set_if_known(work, "unit", d.get("base_unit"))
        fields = work_fields(literal)
        if fields:
            # Do not replace a correct model paraphrase with another only
            # because it has different wording; split a literal long title.
            if same_entity(work["name"], literal) or same_entity(
                work["name"], split_work(literal)[0]
            ):
                work["name"] = fields[0]
                if "canonical_name" in work:
                    work["canonical_name"] = fields[0]
                r["v199_work_source"] = fields[3]
            work["attributes"].update(fields[1])
            if not r.get("conditions"):
                r["conditions"] = fields[2]
        r["v199_verified_cells"] = copy.deepcopy(cells)
    elif (
        kind == "labor_norm"
        and res["type"] == "norm"
        and literal
        and source_support(work, "work", c)
    ):
        missing = set(d.get("incomplete_columns", []))
        if "labor_cost_person_hour" not in missing and same_entity(res["name"], "затраты труда"):
            set_if_known(res, "quantity", number(cells.get("labor_cost_person_hour")))
            res["unit"] = "чел.-ч"
            if "work_quantity" not in missing:
                set_if_known(work, "quantity", number(cells.get("work_quantity")))
            if "unit" not in missing and "unit:degree_unknown" not in missing:
                set_if_known(work, "unit", normalize_unit(cells.get("unit")))


def norm_label(name: str, selected: str) -> bool:
    if same_entity(name, selected):
        return True
    # Match the full source row's disjunction, not a different material;
    # reconstruct the ellipsis around "или" only for a common noun.
    n = name_form(name)
    full = name_form(selected)
    alt = re.fullmatch(r"([а-яё-]+)\s+([а-яё-]+)\s+или\s+([а-яё-]+)", full)
    if alt:
        return set(n.split()) in ({alt[1], alt[2]}, {alt[1], alt[3]})
    return False


def norm_scope(name: str, d: Record) -> str:
    result = canonical_work(name)
    # A qualifier explicitly present in the selected variant group is
    # authoritative; absence of reinforcement never implies "неармированный".
    group = name_form(d.get("group_heading") or "")
    title = name_form(d.get("title") or "")
    if re.search(r"\bкладка перегородок из кирпича неармированных\b", group) and (
        result in ("кладка кирпичных перегородок", "кладка перегородок из кирпича")
    ):
        result = "кладка неармированных кирпичных перегородок"
    elif re.search(r"\bкладка перегородок из кирпича армированных\b", group) and (
        result in ("кладка кирпичных перегородок", "кладка перегородок из кирпича")
    ):
        result = "кладка армированных кирпичных перегородок"
    if re.search(r"\bкладка армированных стен из кирпича\b", title):
        variant = name_form(d.get("variant_source") or "")
        side = re.match(r"(наружных|внутренних)\b", variant)
        if side and re.match(r"кладка (?:армированных )?.*стен", result):
            # Preserve a design complexity qualifier when the source selects it.
            m = re.match(r"(?:наружных|внутренних)\s+(простых|сложных)\b", variant)
            result = (
                "кладка армированных " + ((m[1] + " ") if m else "") + side[1] + " кирпичных стен"
            )
    return result


def norm_fields(c: Record, r: Record) -> bool:
    d = c.get("v195_norm", {})
    if d.get("status") != "verified":
        return False
    res = r["resource"]
    work = r["work"]
    if res["type"] != d["resource_type"] or work["attributes"].get("norm_code") not in (
        None,
        d["code"],
    ):
        return False
    name = res["name"]
    match = norm_matches(r, d) or norm_label(name, d["resource_name"])
    if res["type"] == "norm" and name_form(name) in {
        "чел.-ч",
        "чел.-ч.",
        "средний разряд работы",
        "затраты труда",
    }:
        # A unit or average grade is not the norm name; only the one
        # verified labour-hour row can resolve it.
        match = match or (
            d["resource_name"] == "затраты труда" and "средний разряд" in name_form(c["quote"])
        )
    if not match:
        return False
    res["name"] = d["resource_name"]
    if "canonical_name" in res:
        res["canonical_name"] = res["name"]
    for k in ("quantity", "unit", "per_quantity", "per_unit"):
        if k in d:
            res[k] = d[k]
    if d.get("value") in ("П", "п"):
        res["quantity"] = None
    work["name"] = norm_scope(work["name"], d)
    if "canonical_name" in work:
        work["canonical_name"] = work["name"]
    attrs = work["attributes"]
    if attrs.get("norm_code") not in (None, d["code"]):
        return False
    attrs["norm_code"] = d["code"]
    attrs.update(d.get("work_attributes", {}))
    if "неармированн" in name_form(d.get("group_heading") or ""):
        attrs["reinforced"] = False
    elif re.search(
        r"\bармированн",
        name_form(d.get("title") or "") + " " + name_form(d.get("group_heading") or ""),
    ):
        attrs["reinforced"] = True
    set_if_known(work, "quantity", d.get("per_quantity"))
    set_if_known(work, "unit", d.get("per_unit"))
    if not r.get("conditions"):
        r["conditions"] = d.get("work_conditions")
    r["norm_source"] = copy.deepcopy(d)
    return True


def repair(row: Record, chunks: list[Record], result: Record) -> Record:
    if result is None:
        return None
    out = copy.deepcopy(result)
    _, frames = sources(row, chunks)
    audit = []
    normalized_rows = set()
    keep = []
    for r in out.get("relations", []):
        before = copy.deepcopy(r)
        owners = [c for c in chunks if r["quote"] in c["quote"]]
        if len(owners) == 1:
            c = owners[0]
            table_fields(c, r)
            exact_crew(row, c, r)
            d = c.get("v195_norm", {})
            if d.get("status") == "verified" and norm_fields(c, r):
                # Multiple proposed lexical alternatives are one catalogue
                # row with one selected numeric cell. No duplicate norm.
                ident = (c["span"], d["code"], d.get("resource_code"), d["resource_name"])
                if ident in normalized_rows:
                    audit.append({"before": before, "reason": "duplicate_same_verified_norm_cell"})
                    continue
                normalized_rows.add(ident)
                r["variant_id"] = None
            if c["kind"] == "prose":
                matched = [x for x in frames if r["quote"] in x["quote"] and compatible(r, x)]
                if len(matched) == 1:
                    x = matched[0]
                    # Source proves the same operation family and patient.
                    # Only extend a name when the current label is a literal
                    # prefix, or both are the same masonry entity.
                    a, b = name_form(r["work"]["name"]), name_form(x["work"]["name"])
                    if b.startswith(a + " ") or (
                        a.startswith("кладка ")
                        and b.startswith("кладка ")
                        and set(a.split()) <= set(b.split())
                    ):
                        r["work"]["name"] = x["work"]["name"]
                    for key in ("grade", "count"):
                        if r["resource"].get(key) is None:
                            set_if_known(r["resource"], key, x["resource"].get(key))
                    if not r.get("conditions"):
                        r["conditions"] = x.get("conditions")
                    for k, val in x["work"]["attributes"].items():
                        r["work"]["attributes"].setdefault(k, val)
        if r != before:
            audit.append(
                {
                    "before": before,
                    "after_work": r["work"]["name"],
                    "reason": "verified_same_row_or_role",
                }
            )
        keep.append(r)
    # A labour-cost row is not a staff roster: remove only a contrary
    # classification of the same operator when a verified norm is present.
    final = []
    for r in keep:
        owners = [c for c in chunks if r["quote"] in c["quote"]]
        if len(owners) == 1:
            c = owners[0]
            d = c.get("v195_norm", {})
            if (
                d.get("status") == "verified"
                and d.get("resource_type") == "norm"
                and r["resource"]["type"] == "labor"
                and any(x[0] == c["span"] for x in normalized_rows)
                and (name_form(r["resource"]["name"]) in {"машинист", "рабочий", "строитель"})
            ):
                audit.append({"before": r, "reason": "hours_are_not_staff_count"})
                continue
        final.append(r)
    out["relations"] = final
    out["v199_model_audit"] = audit
    validate(out.get("relations", []), row["text"])
    return out
