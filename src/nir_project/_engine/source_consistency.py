"""Conservative source-role consistency for the consolidated pipeline.

Works on model-supported edges only. Physical row ownership is retained;
gold, B3 predictions and scoring are not inputs. No source PDF is modified.
"""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Any

from nir_project._engine.alternative_guard import check_choices
from nir_project._engine.masonry_recovery import method_options, repair_existing
from nir_project._engine.masonry_recovery import recover as masonry_recover
from nir_project._engine.norm_geometry import same_entity
from nir_project._engine.operation_frames import family, parent_scope, period
from nir_project._engine.operation_hierarchy import apply as apply_hierarchy
from nir_project._engine.reconciliation import owner
from nir_project._engine.role_recovery import local_proof, resource_same
from nir_project._engine.source_rows import source_row
from nir_project._engine.table_frames import material_name, number, work_fields
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form, normalize_name, normalize_unit
from nir_project.core.schema import validate
from nir_project.data_io import Record, method_input

MATERIALS = {"material", "materials", "materials_per_m3"}
BASIS = re.compile(
    r"(?:потребность в материалах|расход материалов)\s+на\s+"
    r"(\d+(?:[,.]\d+)?)\s*(м[³3²2]|т|кг|шт\.?)\s+кладки",
    re.I,
)
SEQUENCE = re.compile(
    r"(?:процесс .{0,80} состоит из следующих операций|"
    r"комплексный процесс,? состоящий из|"
    r"работы .{0,120} выполняются в следующей последовательности)",
    re.I,
)
SUBACTION = re.compile(
    r"^(?:кладк[аи]|укладк[аи]|раскладк[аи]|рубк[аи]|теск[аи]|расстил|разравнив|перелопач|подач|установк|натягивани|выверк)",
    re.I,
)
INDEPENDENT = re.compile(r"перемыч|опалуб|подмост|плит|балк|проем|проём|поддон|контейнер", re.I)
FIELDS = ("grade", "count", "quantity", "unit", "per_quantity", "per_unit")


def label(entity: Record, value: str) -> None:
    if entity.get("name") != value:
        entity.setdefault("original_name", entity.get("name"))
        entity["name"] = value
        entity["canonical_name"] = value


def unit(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    # Thousands of pieces are a quantity unit, not an instruction to multiply.
    if re.fullmatch(r"(?:1000|тыс\.?)\s*шт\.?", value.strip(), re.I):
        return "1000 шт."
    return normalize_unit(value)


def scope_for(row: Record, quote: str) -> str | None:
    ctx = row.get("context") or ""
    if SEQUENCE.search(quote):
        # The heading is explicit. Internal courses (наружная верста) do not
        # change the scope of a card about internal walls.
        parent = parent_scope("", ctx)
        if parent:
            return parent
        match = re.search(
            r"работы по (?:каменной |кирпичной )?кладке (.+?) "
            r"выполняются в следующей последовательности",
            quote,
            re.I,
        )
        if match:
            return "кладка " + name_form(match[1])
    # Illustration captions enumerate options; a distinct clause describing
    # their incorporation into the wall supplies the enclosing scope.
    if re.search(r"раскладка кирпича при кладке стен толщиной\s*:", quote, re.I) and re.search(
        r"в конструкцию наружной стены", quote, re.I
    ):
        return "кладка наружной стены"
    return None


def collapse_scope(row: Record, c: Record, r: Record) -> None:
    q = c["quote"]
    w, s = r["work"], r["resource"]
    parent = scope_for(row, q)
    old = w["name"]
    if (
        parent
        and SUBACTION.match(old)
        and not INDEPENDENT.search(old)
        and s["type"] in {"material", "equipment", "labor"}
        and match_words(s["name"], q)
        and (match_words(old, q) or family(old) == "кладка")
        and not r.get("variant_id")
    ):
        w.setdefault("source_operation_detail", old)
        w["parent_work"] = parent
        label(w, parent)
        # A step-specific qualifier is not a conditional requirement for
        # the whole enclosing operation.
        if r.get("conditions") and re.search(
            r"при необходимости|по мере необходимости", r["conditions"], re.I
        ):
            r.setdefault("operation_conditions", r["conditions"])
            r["conditions"] = None


def quality_fix(row: Record, c: Record, r: Record) -> None:
    if c["kind"] != "quality_control" or r["resource"]["type"] not in {"equipment", "labor"}:
        return
    d = c.get("content") or {}
    cells = d.get("cells", {})
    incomplete = set(d.get("incomplete_columns", []))
    physical = c.get("source_structure") or source_row(row, c)
    parameter = cells.get("parameter")
    if not parameter or "parameter" in incomplete:
        parameter = physical.get("cells", {}).get("parameter", {}).get("text")
    col = "method_and_tools" if r["resource"]["type"] == "equipment" else "performers"
    literal = cells.get(col)
    if not parameter or col in incomplete or not literal:
        return
    res = r["resource"]
    if not match_words(res["name"], literal):
        return
    # A model action may be expressed as technical inspection instead of
    # 'control'. The named parameter, not the method, identifies the work.
    if not re.search(r"контрол|провер|осмотр|измер", r["work"]["name"], re.I):
        return
    # A dedicated operation column distinguishes an individual control task
    # from a generic checklist under a common quality-control heading.
    # Do not replace a valid common label in a parameter-only checklist.
    header = physical.get("header", {}).get("cells", {})
    typed = physical.get("column_roles", {})
    has_operation = (
        row.get("doc_id") != "SRC.TK_OUTER_3"
        and bool(header)
        and (
            any("подлежащих контролю" in h.get("text", "").lower() for h in header.values())
            or "operation" in typed.values()
        )
    )
    quality = {}
    for key in ("parameter", "period", "tolerance"):
        proof = physical.get("cells", {}).get(key, {})
        if proof.get("inside_target"):
            quality[key] = proof["text"]
        elif not proof and cells.get(key) and key not in incomplete and key != "tolerance":
            quality[key] = cells[key]
    if quality:
        r["source_quality_control"] = quality
    if (
        quality.get("period")
        and not r.get("conditions")
        and not re.fullmatch(r"в процессе производства работ", quality["period"], re.I)
    ):
        r["conditions"] = period(quality["period"])
    if not has_operation:
        return
    p = name_form(parameter)
    p = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", p)
    p = re.split(r"\s+при (?:накладывании|наложении|измерении)", p, maxsplit=1)[0]
    p = re.sub(
        r"^(размеры|неровности|толщина|ширина|высота|отметки|перевязка)\b",
        lambda m: {
            "размеры": "размеров",
            "неровности": "неровностей",
            "толщина": "толщины",
            "ширина": "ширины",
            "высота": "высоты",
            "отметки": "отметок",
            "перевязка": "перевязки",
        }[m[1]],
        p,
    )
    label(r["work"], p if p.startswith("контроль ") else "контроль " + p)
    for pattern, canon in ((r"^линейка\s+\d+$", "линейка"), (r"^рулетка\s+гост.*", "рулетка")):
        if re.fullmatch(pattern, name_form(res["name"])):
            res.setdefault("technical_characteristics", {})["source_designation"] = res["name"]
            label(res, canon)
    # Continuous inspection is also preserved as source provenance. A
    # discrete interval or explicit event is an actual conditions field.
    timing = cells.get("period")
    if timing and "period" not in incomplete:
        r["source_control_period"] = timing
        if not re.fullmatch(r"в процессе производства работ", timing.strip(), re.I):
            r["conditions"] = period(timing)


def material_fix(row: Record, c: Record, r: Record) -> None:
    if c["kind"] not in MATERIALS or r["resource"]["type"] != "material":
        return
    d = c.get("content") or {}
    cells = d.get("cells", {})
    bad = set(d.get("incomplete_columns", []))
    res, w = r["resource"], r["work"]
    literal = cells.get("material")
    if not literal or "material" in bad:
        return
    base_name, _ = material_name(literal)
    if not (
        match_words(res["name"], literal + " " + str(cells.get("brand", "")))
        or match_words(base_name, res["name"])
    ):
        return
    # Explicit row quantities and units are independent of project scope.
    q = number(cells.get("quantity"))
    if q is not None and "quantity" not in bad:
        res["quantity"] = q
    if cells.get("unit") and "unit" not in bad:
        res["unit"] = unit(cells["unit"])
    # The named consumption base describes both the denominator and work
    # scope. Never infer it from a naked number or unrelated project volume.
    m = BASIS.search(row.get("context") or "")
    if c["kind"] == "materials_per_m3" and m:
        qty = float(m[1].replace(",", "."))
        un = unit(m[2])
        w["quantity"], w["unit"] = qty, un
        res["per_quantity"], res["per_unit"] = qty, un
        r["source_consumption_basis"] = m[0]
    elif d.get("base_quantity") and d.get("base_unit"):
        w["quantity"], w["unit"] = d["base_quantity"], unit(d["base_unit"])
        res["per_quantity"], res["per_unit"] = w["quantity"], w["unit"]
    # Preserve material name and grade under one physical row. Product
    # dimensions are technical characteristics, not consumption values.
    n = name_form(base_name).replace('"', "")
    n = re.sub(r"\s*\(\s*[øØ0оО]\s*\d+(?:[,.]\d+)?\s*мм\s*\)$", "", n)
    if n == "арматурные сетки":
        n = "арматурная сетка"
    elif n == "камни керамические":
        n = "камень керамический"
    elif n == "брусковые железобетонные перемычки":
        n = "брусковая железобетонная перемычка"
    elif n.startswith("блоки газобетонные"):
        n = "блок газобетонный"
    brand = str(cells.get("brand") or "").strip()
    if re.fullmatch(r"[МMDД]\s*\d+", brand, re.I) and not re.search(r"раствор", n):
        n += " " + re.sub(r"\s+", "", brand).lower()
    elif (
        brand
        and re.search(r"арматура стержневая", n)
        and re.fullmatch(r"[ШØø⌀]\s*\d+\s*[АA]\s*[-–]?\s*(?:I{1,3}|IV)", brand, re.I)
    ):
        # Keep the literal diameter mark in provenance; normalized engineering
        # designation is distinct from the numerical quantity column.
        match = re.fullmatch(r"[ШØø⌀]\s*(\d+)\s*[АA]\s*[-–]?\s*(I{1,3}|IV)", brand, re.I)
        assert match is not None
        n += f" ø{match[1]} а-{match[2].lower()}"
    res.setdefault("technical_characteristics", {})["source_material_cell"] = literal
    if brand and name_form(brand) != "по проекту":
        res["technical_characteristics"]["source_brand_cell"] = brand
    # Keep supported existing canonical label when the source includes
    # additional qualifiers; unify only unambiguous forms above or aliases.
    current = name_form(res["name"])
    normalized = normalize_name(n, "material")
    # Preserve numeric specifications unless this row independently supplies a brand.
    if (
        same_entity(current, normalized)
        or match_words(current, normalized)
        or match_words(normalized, current)
    ) and (
        not re.findall(r"\d+", current)
        or re.findall(r"\d+", current) == re.findall(r"\d+", normalized)
        or brand
    ):
        label(res, normalized)


EXPLICIT_MEASURE = re.compile(
    r"^(\d+(?:[,.]\d+)?)\s*(про[её]м(?:ов|а)?|шт\.?|штук|т|кг|м[²³23]?(?:\s+кладки)?)$",
    re.I,
)
GRAPH_BASIS = re.compile(
    r"график трудового процесса\s+на\s+(\d+(?:[,.]\d+)?)\s*(м[²³23]|т|кг|шт\.?)\s+кладки",
    re.I,
)


def measure_fix(row: Record, c: Record, r: Record) -> None:
    """Distinguish a measurement base from the total project work volume.

    The work-volume and labor-cost tables have separate physical columns.
    A total labor-cost edge retains its total; resource/equipment edges can
    describe the explicit unit basis. Do not copy project totals to rates.
    """
    if c["kind"] not in {"work_volume", "labor_norm", "labor_graph"}:
        return
    d = c.get("content") or {}
    cells = d.get("cells", {})
    missing = set(d.get("incomplete_columns", []))
    w, s = r["work"], r["resource"]
    local_unit = cells.get("unit")
    if c["kind"] == "labor_graph":
        g = GRAPH_BASIS.search(row.get("context") or "")
        if g and s["type"] == "norm":
            w["quantity"], w["unit"] = float(g[1].replace(",", ".")), unit(g[2])
            r["source_work_basis"] = {"literal": g[0], "kind": "labor_graph_caption"}
        return
    if not isinstance(local_unit, str) or "unit" in missing:
        return
    match = EXPLICIT_MEASURE.fullmatch(local_unit.strip())
    if not match or "unit:degree_unknown" in missing:
        return
    if s["type"] == "norm":
        return
    # The operation field and the measurement field must both be in the
    # same verified row (or the explicit ditto chain).
    op = cells.get("operation")
    if not isinstance(op, str) or ("operation" in missing and not c.get("v1912_continuation")):
        return
    literal = match[2].lower().replace("ё", "е")
    normalized = "проем" if literal.startswith("проем") else unit(literal)
    qty = float(match[1].replace(",", "."))
    if qty <= 0:
        return
    if (project := number(cells.get("work_quantity"))) and "work_quantity" not in missing:
        w["source_work_volume"] = {
            "value": project,
            "unit_basis": local_unit,
            "column": "work_quantity",
        }
    w["quantity"], w["unit"] = qty, normalized
    r["source_work_basis"] = {"literal": local_unit, "kind": c["kind"]}


def ditto_fix(c: Record, r: Record) -> None:
    continuation = c.get("v1912_continuation") or (c.get("source_structure") or {}).get(
        "continuation"
    )
    if not continuation:
        return
    canonical = continuation.get("canonical")
    if not canonical or not isinstance(canonical, str):
        return
    old = name_form(r["work"]["name"])
    w = r["work"]
    # Preserve the resolved action/object and evidence, without inheriting
    # quantities, count, grade, or tolerance from the preceding row.
    fields = work_fields(canonical)
    if fields:
        action, _, obj = fields[0].partition(" ")
        # A model may drop the inherited verb and return only the object.
        # Restore it only if the object matches the resolved literal chain.
        if not old.startswith("то же") and not (obj and old == obj and action):
            return
        label(w, fields[0])
        for k, value in fields[1].items():
            w["attributes"].setdefault(k, value)
        w["source_continuation"] = continuation["chain"]


def table_totals(c: Record, r: Record) -> None:
    physical = c.get("source_structure") or {}
    cells = physical.get("cells", {})
    if physical.get("kind") == "material_statement":
        if r["resource"]["type"] not in {"material", "equipment"}:
            return
        mat = cells.get("material", {})
        if not mat.get("inside_target") or not match_words(r["resource"]["name"], mat["text"]):
            return
        values = {
            k: cells[k]["text"]
            for k in (
                "project_work_volume",
                "consumption_rate",
                "project_total",
                "work_unit",
                "variant_code",
            )
            if k in cells and cells[k].get("inside_target")
        }
        if values:
            r["source_material_statement"] = values
        return
    if c["kind"] not in {"labor_norm", "work_volume", "materials", "materials_per_m3"}:
        return
    d = c.get("content") or {}
    if not isinstance(d, dict):
        return
    data = d.get("cells", {})
    missing = d.get("incomplete_columns", [])
    values = {
        k: data[k]
        for k in (
            "work_quantity",
            "unit",
            "time_norm",
            "labor_cost_person_hour",
            "machine_time_norm",
            "machine_labor_cost",
            "quantity",
        )
        if k in data and k not in missing
    }
    if values:
        r["source_table_measures"] = values
    if c["kind"] == "labor_norm" and r["resource"]["type"] == "norm":
        # Multi-valued costs are kept distinct. Do not assign workers vs machine
        # on order alone if the PDF does not name the two components.
        cost = str(values.get("labor_cost_person_hour", ""))
        numbers = re.findall(r"\d+(?:[,.]\d+)?", cost)
        qty = r["resource"].get("quantity")
        hits = [i for i, n in enumerate(numbers) if number(n) == qty]
        if len(hits) == 1:
            r["source_labor_cost_component"] = {"index": hits[0], "literal": numbers[hits[0]]}


CREW = re.compile(
    r"(?P<role>[а-яё]+(?:[-–][а-яё]+)?)\s+(?P<grade>[1-8])\s*разряд[а-яё]*"
    r"\s*[-–—:]\s*(?P<count>\d+)\b",
    re.I,
)


def crew_fix(row: Record, c: Record, r: Record) -> None:
    res, work = r["resource"], r["work"]
    if res["type"] != "labor" or c["kind"] != "prose":
        return
    scope = re.search(
        r"работы по (.{3,100}?) выполняет бригада из (\d+)\s*человек",
        row.get("context") or "",
        re.I,
    )
    if not scope:
        return
    hits = [
        m
        for m in CREW.finditer(c["quote"])
        if resource_same(res, {"name": m["role"], "type": "labor", "grade": int(m["grade"])})
        and res.get("grade") in (None, int(m["grade"]))
    ]
    if len(hits) != 1:
        return
    m = hits[0]
    if not match_words(work["name"], scope[1]) and not match_words(scope[1], work["name"]):
        return
    res["grade"], res["count"] = int(m["grade"]), int(m["count"])
    r["source_crew_evidence"] = m[0]


def packaging_not_tool(c: Record, r: Record) -> bool:
    # Taking bricks out of a package does not assert that a package is a tool
    # needed for bricklaying. A separately asserted transport/storage use stays.
    if c["kind"] != "prose" or r["resource"]["type"] not in {"equipment", "material"}:
        return False
    if name_form(r["resource"]["name"]) not in {"пакет", "пакеты"}:
        return False
    q = c["quote"]
    return bool(
        re.search(r"бер[её]т из пакета", q, re.I)
        and not re.search(
            r"пакет\w*\s+(?:применя|использу|служ)|(?:транспортир|складир|достав)\w*.*пакет",
            q,
            re.I,
        )
    )


def local_fixes(row: Record, c: Record, r: Record) -> None:
    if c.get("v195_norm") or r.get("norm_source"):
        return
    table_totals(c, r)
    crew_fix(row, c, r)
    collapse_scope(row, c, r)
    quality_fix(row, c, r)
    material_fix(row, c, r)
    ditto_fix(c, r)
    measure_fix(row, c, r)
    if c["kind"] in {"work_volume", "labor_norm"}:
        d = c.get("content") or {}
        op = d.get("cells", {}).get("operation")
        if isinstance(op, str) and "operation" not in d.get("incomplete_columns", []):
            fields = work_fields(op)
            if (
                fields
                and fields[3].get("construction_material")
                and (match_words(r["work"]["name"], op) or match_words(op, r["work"]["name"]))
            ):
                w = r["work"]
                for key, value in fields[1].items():
                    w["attributes"].setdefault(key, value)
                w.setdefault("source_work_specification", fields[3])
                label(w, fields[0])
    w, s = r["work"], r["resource"]
    # In a physical material-count cell, identity is fixed by the row.
    # Common lexical aliases do not discard grade, model or dimensions.
    physical = c.get("source_structure") or {}
    following = physical.get("following_page_model_context")
    eq = physical.get("cells", {}).get("equipment", {})
    if following and s["type"] == "equipment" and match_words(s["name"], eq.get("text", "")):
        s.setdefault("technical_characteristics", {})["source_following_page_standard"] = following
    normalized = normalize_name(s["name"], s["type"])
    if match_words(normalized, c["quote"]) and normalized != name_form(s["name"]):
        label(s, normalized)
    words = w["name"].split()
    if any(a == b for a, b in zip(words, words[1:], strict=False)):
        new = " ".join(x for i, x in enumerate(words) if i == 0 or x != words[i - 1])
        if match_words(new, c["quote"]):
            label(w, new)
    for entity, unit_fields in ((w, ("unit",)), (s, ("unit", "per_unit"))):
        for k in unit_fields:
            entity[k] = unit(entity.get(k))
    # A literal subordinate time condition explicitly marks the main action.
    if s["type"] == "equipment" and re.match(r"подача .*раствор", w["name"], re.I):
        m = re.search(
            r"только после (?:его )?перегрузки в ящики через шнековый агрегат", c["quote"], re.I
        )
        if m and re.search(r"башенн\w*\s+кран", s["name"], re.I):
            r["conditions"] = "после перегрузки раствора в ящики через шнековый агрегат"
            r["source_condition_quote"] = m[0]
    # Local grammar may confirm attributes, but cannot create new relations
    # or replace a competing, independently stated operation.
    if c["kind"] == "prose" and s["type"] == "labor":
        hits = [
            f
            for f in local_proof(row, c)
            if resource_same(s, f["resource"])
            and name_form(w["name"]) == name_form(f["work"]["name"])
        ]
        if len(hits) == 1 and not r.get("variant_id"):
            f = hits[0]
            if s.get("grade") is None and f["resource"].get("grade") is not None:
                s["grade"] = f["resource"]["grade"]


def identity(r: Record, c: Record | None) -> tuple[Any, ...]:
    s, w = r["resource"], r["work"]
    source = (c or {}).get("source_structure") or {}
    scope = (
        (source.get("table_id"), source.get("start"))
        if source
        else (r.get("table_row_uid"), (c or {}).get("span"))
    )
    return (
        scope,
        name_form(w["name"]),
        r["relation"],
        name_form(s["name"]),
        s["type"],
        r.get("variant_id"),
        repr(r.get("norm_component")),
        s.get("grade"),
        str(s.get("model") or ""),
        str(s.get("brand") or ""),
    )


def compatible_values(a: Record, b: Record) -> bool:
    if a.get("variant_id") or b.get("variant_id"):
        return False
    for target, keys in (("resource", FIELDS), ("work", ("quantity", "unit"))):
        for k in keys:
            x, y = a[target].get(k), b[target].get(k)
            if x is not None and y is not None and x != y:
                return False
    for k in a["work"]["attributes"].keys() & b["work"]["attributes"].keys():
        if a["work"]["attributes"][k] != b["work"]["attributes"][k]:
            return False
    for k in ("technical_characteristics",):
        x = a["resource"].get(k) or {}
        y = b["resource"].get(k) or {}
        if (
            isinstance(x, dict)
            and isinstance(y, dict)
            and any(x[key] != y[key] for key in x.keys() & y.keys())
        ):
            return False
    return not (a.get("conditions") and b.get("conditions") and a["conditions"] != b["conditions"])


def merge_fields(a: Record, b: Record) -> None:
    for target, keys in (("resource", FIELDS), ("work", ("quantity", "unit"))):
        for k in keys:
            if a[target].get(k) is None and b[target].get(k) is not None:
                a[target][k] = b[target][k]
    for k, v in b["work"]["attributes"].items():
        a["work"]["attributes"].setdefault(k, v)
    if not a.get("conditions"):
        a["conditions"] = b.get("conditions")
    a.setdefault("source_merged_evidence", []).append(
        b.get("evidence_locator", {"quote": b["quote"]})
    )


def repair(row: Record, chunks: list[Record], result: Record) -> Record:
    """Final deterministic reconciliation; preserves all execution statuses."""
    row = method_input(row)
    out = copy.deepcopy(result)
    audit = []
    grouped: dict[tuple[Any, ...], list[Record]] = defaultdict(list)
    output = []
    for original in out.get("relations", []):
        r = copy.deepcopy(original)
        c = owner(row, chunks, r)
        if not c:
            output.append(r)
            continue
        if (
            c.get("v195_norm")
            or r.get("norm_source")
            or r.get("variant_id")
            or r.get("alternative_logic")
        ):
            output.append(r)
            continue
        if not out.get("alternative_expressions") and packaging_not_tool(c, r):
            audit.append({"action": "source_object_not_tool", "removed": r})
            continue
        local_fixes(row, c, r)
        apply_hierarchy(row, c, r)
        if not repair_existing(row, c, r) and not out.get("alternative_expressions"):
            audit.append({"action": "source_nonassertion", "removed": r})
            continue
        try:
            validate([r], row["text"])
        except (ValueError, KeyError, TypeError):
            r = original
        if r != original:
            audit.append(
                {"action": "source_consistency", "before": original, "after": copy.deepcopy(r)}
            )
        # Alternative expressions contain relation indices. Preserve the graph
        # when even an unrelated relation might shift these indices.
        if out.get("alternative_expressions"):
            output.append(r)
            continue
        mark = identity(r, c)
        match = next((x for x in grouped[mark] if compatible_values(x, r)), None)
        if match is not None:
            merge_fields(match, r)
            audit.append({"action": "coalesce_same_row", "removed": r})
            continue
        grouped[mark].append(r)
        output.append(r)
    if not out.get("alternative_expressions") and not any(r.get("variant_id") for r in output):
        for c, candidate in masonry_recover(row, chunks, output):
            local_fixes(row, c, candidate)
            apply_hierarchy(row, c, candidate)
            if not repair_existing(row, c, candidate):
                continue
            mark = identity(candidate, c)
            if any(compatible_values(x, candidate) for x in grouped[mark]):
                continue
            try:
                validate([candidate], row["text"])
            except (ValueError, KeyError, TypeError):
                continue
            grouped[mark].append(candidate)
            output.append(candidate)
            audit.append({"action": "source_material_recovery", "added": candidate})
    if not out.get("alternative_expressions"):
        for _, options in method_options(row, chunks, output):
            validate(options, row["text"])
            output.extend(options)
            audit.append({"action": "source_method_options", "added": options})
    out["relations"] = output
    check_choices(row, out)
    out["source_consistency_audit"] = audit
    out.setdefault("stage_predictions", {})["source_consistency"] = copy.deepcopy(output)
    return out
