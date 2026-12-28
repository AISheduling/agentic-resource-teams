"""Source-only norm declaration recovery; no annotation or metric dependencies."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import Any

from nir_project._engine.norm_geometry import (
    CODE,
    EMPTY,
    MATERIAL_CODE,
    PROJECT,
    base_value,
    canonical_resource,
    norm_number,
    proof,
    row_owner,
)
from nir_project._engine.norm_geometry import declaration as old_declaration
from nir_project.core import pdf_layout as layout
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.data_io import Record


@cache
def declaration(doc: str, page: int, row_start: int, code: str) -> Record:
    old = old_declaration(doc, page, row_start, code)
    parts = [
        (p, layout.pages()[doc, p] if p < page else layout.pages()[doc, p][:row_start])
        for p in range(1, page + 1)
        if (doc, p) in layout.pages()
    ]
    joined = "\n".join(t for _, t in parts)
    tables = list(re.finditer(r"Таблица ГЭСН\s+(\d{2}-\d{2}-\d{3})", joined))
    if not tables or tables[-1][1] != code[:-3]:
        return old
    start = tables[-1].start()
    m = re.search(r"Измеритель\s*:", joined[start:], re.I)
    if not m:
        return old
    begin = start + m.end()
    h = re.search(r"Код ресурса", joined[begin:], re.I)
    if not h:
        return old
    region = joined[begin : begin + h.start()]
    # References inside unit selectors and adjustment clauses are not headings.
    hits = []
    for hit in CODE.finditer(region):
        if hit[0][:-3] != code[:-3]:
            continue
        prev = region[: hit.start()]
        if prev.count("(") > prev.count(")"):
            continue
        if re.search(r"(?:к\s+норм(?:е|ам)|по|,\s*" + CODE.pattern + r")\s*$", prev, re.I):
            continue
        if re.search(CODE.pattern + r"\s*,\s*$", prev):
            continue
        hits.append(hit)
    selected = [k for k, h in enumerate(hits) if h[0] == code]
    if len(selected) != 1:
        return old
    i = selected[0]
    hit = hits[i]
    tail = region[hit.end() : hits[i + 1].start() if i + 1 < len(hits) else len(region)]
    tail = re.sub(r"ГЭСН\s+81-02-\d{2}-\d{4}\s+[^\n]*?\s+\d{2,4}(?=\s|$)", " ", tail)
    tail = tail.strip()
    tail = re.sub(r"\s+[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁа-яё-]+){1,14}\s*:\s*$", "", tail)
    variant = layout.clean(tail).strip(" :;")
    if not variant or not re.search(r"[а-яё]", variant, re.I):
        return old
    pos = begin + hit.start()
    for pg, t in parts:
        if pos + len(code) <= len(t) and pos >= 0:
            old = dict(
                old,
                declaration_code=proof(doc, pg, pos, pos + len(code)),
                variant_source=variant,
                table_preamble=joined[start:begin],
            )
            break
        pos -= len(t) + 1
    return old


def resolve_variant(snapshot: str | None, declared: Record) -> str | None:
    literal = declared.get("variant_source") or ""
    if not literal:
        return None
    if not snapshot:
        return literal
    a, b = name_form(snapshot), name_form(literal)
    if a == b or b.startswith(a + " "):
        return literal
    # In some rows the source declaration has a following variant-group heading.
    # An already complete snapshot prefix is valid only when the literal starts there.
    if b.startswith(a) and snapshot[-1:] in ",;":
        return literal
    if a.startswith(b + " ") and re.search(r"к норм[еа]", b):
        return snapshot
    return None


@cache
def unit_catalogue() -> defaultdict[tuple[Any, str], list[tuple[str, Record]]]:
    out = defaultdict(list)
    for ident, p in layout.snapshot()["pages"].items():
        doc, pg = ident.rsplit(":", 1)
        for r in p["rows"]:
            if r["kind"] != "gesn_norm":
                continue
            vals, missing, evidence = layout.values(r, r["start"], r["end"])
            if (
                not vals.get("resource_code")
                or not vals.get("resource_name")
                or "unit" in missing
                or "unit:degree_unknown" in missing
            ):
                continue
            unit = normalize_unit(vals.get("unit", ""))
            if unit not in {"м", "м²", "м³"}:
                continue
            loc = [e for e in evidence if e["column"] == "unit"]
            if len(loc) == 1:
                out[(vals["resource_code"], name_form(vals["resource_name"]))].append(
                    (unit, proof(doc, int(pg), loc[0]["start"], loc[0]["end"]))
                )
    return out


@cache
def pdf_unit_proofs() -> tuple[dict[tuple[Any, Any, Any], Any], Any]:
    path = Path("data/prepared/unit_evidence.json")
    if not path.is_file():
        return {}, None
    record = json.loads(path.read_text(encoding="utf-8"))
    return {
        (r["doc_id"], r["page"], r["row_start"]): r for r in record["confirmed_plain_meter_units"]
    }, record["pdf_sha256"]


def verified_pdf_unit(
    doc: str, page: int, raw_row: Record, resource_code: str | None, evidence: list[Record]
) -> tuple[Any, Record] | tuple[None, None]:
    records, pdf_sha = pdf_unit_proofs()
    r = records.get((doc, page, raw_row["start"]))
    if not r:
        return None, None
    snap = layout.snapshot()["pages"][f"{doc}:{page}"]
    units = [e for e in evidence if e["column"] == "unit"]
    if (
        r["page_sha256"] != snap["sha256"]
        or r["row_end"] != raw_row["end"]
        or r["resource_code"] != resource_code
        or len(units) != 1
        or units[0]["bbox"] != r["unit_bbox"]
        or (units[0]["start"], units[0]["end"]) != (r["unit_start"], r["unit_end"])
        or layout.pages()[doc, page][r["unit_start"] : r["unit_end"]] != r["unit"]
    ):
        return None, None
    return r["unit"], dict(
        proof(doc, page, r["unit_start"], r["unit_end"]),
        pdf_sha256=pdf_sha,
        verification="original_pdf_bbox",
    )


def recover_unit(code: str | None, name: str) -> tuple[str | None, Record | None]:
    candidates = unit_catalogue().get((code, name_form(name)), [])
    units = {u for u, _ in candidates}
    return candidates[0] if len(units) == 1 else (None, None)


# Separate exact dimensional phrases, execution conditions, and action/object.
# A dimension is extracted only from its own attribute/explicit variant, never
# the first number on a resource row.
DIM = re.compile(
    r"\bтолщин(?:ой|а|ы|е|у)(?:\s+(?:стен|стены|кладки|слоя|покрытия))?\s*(\d+(?:[,.]\d+)?)\s*(мм|см)\b",
    re.I,
)
CONDITION = re.compile(r"\b(?:при\s+(?!помощи\b)|в\s+условиях\s+|если\s+|только\s+после\s+)", re.I)
FULL = re.compile(
    r"^(?:кладка|армирование|устройство|установка|монтаж|крепление|расшивка|заполнение|разборка|облицовка|укладка|гидроизоляция|изоляция|возведение|подъ[её]м)\b",
    re.I,
)


def split_work(name: str) -> tuple[str, Record, str | None]:
    name = layout.clean(name or "").strip(" :;,.")
    cond = None
    attrs = {}
    m = CONDITION.search(name)
    if m and m.start() > 0 and FULL.match(name):
        cond = name[m.start() :].strip(" ,;.")
        name = name[: m.start()].rstrip(" ,;—-")
    dims = list(DIM.finditer(name))
    if len(dims) == 1:
        m = dims[0]
        attrs["thickness_mm"] = float(m[1].replace(",", ".")) * (10 if m[2].lower() == "см" else 1)
        name = (name[: m.start()] + " " + name[m.end() :]).strip(" ,;—-")
    return layout.clean(name), attrs, cond


def work_fields(title: str, variant: str, group: str | None) -> tuple[str, Record, str | None]:
    t = layout.clean(title).strip(" :;,.")
    v = layout.clean(variant).strip(" :;,.")
    g = layout.clean(group or "").strip(" :;,.")
    if FULL.match(v):
        raw = v
    elif g and FULL.match(g):
        raw = g
    else:
        raw = t
    name, attrs, conditions = split_work(raw)
    # The qualifier in a separate selected norm row is not part of the name.
    if raw != v:
        _, extra, c = split_work("Устройство " + v)
        # Relative design variants (layers, brick units) identify a distinct
        # construction type; unlike a measurable mm thickness, do not convert
        # them to numeric dimensions or treat them as environmental conditions.
        relative = re.match(
            r"^(?:толщиной\s+)?(в\s+\d+(?:[,.]\d+)?\s+(?:сло[яев]+|кирпич[аей]*))(?=\s|$)", v, re.I
        )
        if relative:
            name += " " + relative[1]
        if c:
            conditions = c
        attrs.update({k: x for k, x in extra.items() if k not in attrs})
        # A bare thickness after an explicit thickness-family heading.
        m = re.match(r"^(\d+(?:[,.]\d+)?)\s*(мм|см)\b", v, re.I)
        if m and re.search(r"толщин", g + " " + t, re.I):
            attrs.setdefault(
                "thickness_mm", float(m[1].replace(",", ".")) * (10 if m[2] == "см" else 1)
            )
            name = re.sub(r"\s+толщиной\s*$", "", name, flags=re.I)
        if (
            not c
            and re.match(r"^(?:при |массой |в \d|с входом |толщиной |высотой )", v, re.I)
            and not extra
            and not relative
        ):
            conditions = v
        # A nominal alternative may change the actual object. Keep it unless
        # it is only a dimension/condition or a repeated parent title.
        if not (c or extra or m or relative or conditions or name_form(v) == name_form(raw)) and v:
            name += " — " + v
    # Finishing is a property of the selected work, not the resource.
    from nir_project._engine.strict_attributes import explicit_attributes

    for k, value in explicit_attributes(raw).items():
        attrs.setdefault(k, value)
    finish = re.search(
        r"\b(?:без облицовки|под штукатурку|с (?:односторонней |двусторонней )?расшивкой швов)\b",
        raw + " " + v,
        re.I,
    )
    if finish:
        attrs.setdefault("finish", finish[0].lower())
    else:
        # Keep the actual finish and material, not just the broad class.
        finish_detail = re.search(r"\bс облицовкой\s+([^;:.]+?)(?=\s+при\s|$)", raw, re.I)
        if finish_detail:
            attrs.setdefault("finish", "облицовка " + finish_detail[1].strip(" ,").lower())
        # A standalone action name already encodes the operation; finish
        # attributes describe a separate explicitly stated finish modifier.
    if re.search(
        r"\b(?:заполнение|заделка|устройство)\s+(?:оконных\s+|дверных\s+)?про[её]мов\b", raw, re.I
    ):
        attrs.setdefault("openings", True)
    # Preserve material and object specifications; normalize only productive
    # postpositive adjective placement for the unambiguous brick noun phrase.
    name = re.sub(r"\bкладка стен кирпичных\b", "кладка кирпичных стен", name, flags=re.I)
    return name.lower(), attrs, conditions


def catalogue_name(raw: str, kind: str) -> str:
    literal = layout.clean(raw).strip(" ,;").lower()
    name = canonical_resource(raw, kind)
    if re.match(r"^растворы\s+\w+ые\s+\w+ые\b", literal):
        name = literal
    # Productive plural head with unchanged prepositional complement.
    if kind == "equipment":
        name = re.sub(
            r"^краны\s+(на\s+[^,]+),?\s*грузопод[ъь][её]мность\s+",
            r"кран \1 грузоподъемностью ",
            name,
        )
        name = re.sub(
            r"^автомобили\s+([а-яё-]+)ые\s*,?\s*грузопод[ъь][её]мность\s+",
            r"автомобиль \1ый грузоподъемностью ",
            name,
        )
    # Punctuation between name and technical specifications is formatting,
    # not semantic content. Preserve list/alternative punctuation.
    if not re.search(r"\b(?:или|либо)\b", name):
        name = re.sub(r",\s*(?=(?:марка|класс|диаметр|размеры|[мm]\d+)\b)", " ", name)
        if re.search(r"\b[мm]\d+\b", name):
            name = re.sub(r",\s+", " ", name)
    return name


def norm_details(row: Record, chunk: Record) -> Record:
    """Resolve the selected local value and verified same-row context."""
    content = chunk["content"]
    selection = content.get("norm_selection", {})
    raw_row = row_owner(row, chunk)
    code = row.get("target_norm_code")
    if not raw_row or not isinstance(code, str) or not CODE.fullmatch(code):
        return {"status": "unresolved_target"}
    loc = row["text_locator"]
    doc, page = loc["doc_id"], loc["page"]
    if raw_row.get("table_id") != f"{doc}:{code[:-3]}":
        return {"status": "table_code_conflict"}
    key = "norm_" + code
    header = raw_row.get("norm_headers", {}).get(key)
    if (
        not header
        or layout.pages()[doc, header["page"]][header["start"] : header["end"]] != code[-6:]
    ):
        return {"status": "unresolved_column"}
    cells = content["cells"]
    incomplete = set(content.get("incomplete_columns", []))
    all_cells, missing, evidence = layout.values(raw_row, raw_row["start"], raw_row["end"])
    if key in incomplete or key in missing:
        return {"status": "incomplete_selected_value"}
    # A blank selected cell is explicit non-assertion only if the local
    # resource name and unit are present; do not call a clipped row negative.
    if not {"resource_name", "unit"} <= cells.keys() or {"resource_name", "unit"} & incomplete:
        return {"status": "incomplete_resource"}
    value = cells.get(key)
    if value is None:
        # Distinguish an actually empty column from a value outside the span.
        if all_cells.get(key):
            return {"status": "value_outside_span"}
        return {"status": "blank_selected"}
    value = str(value).strip()
    if value in EMPTY:
        return {"status": "blank_selected"}
    if value not in PROJECT and norm_number(value) is None:
        return {"status": "unsupported_value"}
    raw_name = cells["resource_name"]
    # Table geometry sometimes omits overflow from a wrapped name cell.
    # The exact intervening text between name and unit is local evidence only
    # when the full interval lies in this fragment and starts with that cell.
    name_cells = [e for e in evidence if e["column"] == "resource_name"]
    unit_cells = [e for e in evidence if e["column"] == "unit"]
    a, b = loc["start"] + chunk["start"], loc["start"] + chunk["end"]
    name_locator = None
    if len(name_cells) == len(unit_cells) == 1:
        x, y = name_cells[0], unit_cells[0]
        if a <= x["start"] < x["end"] <= y["start"] <= b:
            candidate = layout.pages()[doc, page][x["start"] : y["start"]].strip()
            tail = candidate[len(raw_name) :].strip()
            # Only syntactically continuing descriptions; no new row/code,
            # quantities or section titles may be imported.
            other = [
                e
                for e in evidence
                if e["column"] not in {"resource_name", "unit"}
                and x["start"] <= e["start"] < y["start"]
            ]
            spec_tail = re.match(
                r"^(?:диаметр|длина|ширина|толщина|высота|марка|класс|сорт|тип|размеры|профил[ья]|[мm]\s*\d+|\d+(?:[,.хx×-]\d+)*\s*(?:мм|см)|мм|см)\b",
                tail,
                re.I,
            )
            if candidate == raw_name or (
                candidate.startswith(raw_name)
                and not other
                and spec_tail
                and not re.search(r"\d{2}\.\d+\.\d+|ЗАТРАТЫ|МАТЕРИАЛЫ", tail)
            ):
                raw_name = candidate
                name_locator = proof(doc, page, x["start"], x["start"] + len(candidate))
    code_value = all_cells.get("resource_code")
    code_evidence = [e for e in evidence if e["column"] == "resource_code"]
    code_locator = None
    if code_value and "resource_code" not in missing and len(code_evidence) == 1:
        e = code_evidence[0]
        code_locator = proof(doc, page, e["start"], e["end"])
    else:
        code_value = None
    unit_proof = None
    if "unit:degree_unknown" in incomplete:
        unit, unit_proof = verified_pdf_unit(doc, page, raw_row, code_value, evidence)
        if not unit:
            unit, unit_proof = recover_unit(code_value, raw_name)
        if not unit:
            return {"status": "unresolved_unit"}
    else:
        unit = normalize_unit(cells["unit"])
    if unit == "чел.-ч":
        kind = "norm"
    elif unit == "маш.-ч":
        kind = "equipment"
    elif code_value and MATERIAL_CODE.fullmatch(code_value):
        kind = "material"
    else:
        # A code is optional for labor/machine norms with explicit units;
        # material without positive catalogue evidence is not guessed.
        return {"status": "unresolved_resource_type"}
    declared = declaration(doc, page, raw_row["start"], code)
    title, variant = selection.get("title"), selection.get("variant")
    variant = resolve_variant(variant, declared)
    if (
        not title
        or not variant
        or not declared.get("declaration_code")
        or name_form(title) not in name_form(declared.get("table_preamble", ""))
    ):
        return {"status": "unresolved_work"}
    work, attrs, conditions = work_fields(title, variant, declared.get("group_heading"))
    # Table preamble contains work composition; keep only the relevant
    # verified source codes and headings in per-relation provenance.
    declared = {k: v for k, v in declared.items() if k != "table_preamble"}
    if not work:
        return {"status": "unresolved_work"}
    base_text = declared.get("base_source")
    per, per_unit = base_value(base_text)
    # Missing base must not erase a verified resource relation.
    value_cells = [e for e in evidence if e["column"] == key]
    if len(value_cells) != 1 or not a <= value_cells[0]["start"] < value_cells[0]["end"] <= b:
        return {"status": "unresolved_value_locator"}
    ve = value_cells[0]
    details = dict(
        status="verified",
        row_locator=proof(doc, page, a, b),
        selected_value_locator=proof(doc, page, ve["start"], ve["end"]),
        code=code,
        title=title,
        variant=variant,
        work_name=work,
        work_attributes=attrs,
        work_conditions=conditions,
        unit_context_locator=unit_proof,
        resource_name=catalogue_name(raw_name, kind),
        literal_resource_name=raw_name,
        resource_type=kind,
        resource_code=code_value,
        resource_code_locator=code_locator,
        resource_name_locator=name_locator,
        value=value,
        quantity=norm_number(value),
        unit=unit,
        base=base_text,
        per_quantity=per,
        per_unit=per_unit,
        header_locator=proof(doc, header["page"], header["start"], header["end"]),
        **declared,
    )
    if kind == "norm" and re.fullmatch(r"средний разряд работы\s+\d+(?:[.,]\d+)?", raw_name, re.I):
        details["average_grade"] = float(
            re.findall(r"\d+(?:[.,]\d+)?", raw_name)[-1].replace(",", ".")
        )
    return details
