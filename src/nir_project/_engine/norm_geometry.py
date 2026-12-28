"""Source-only norm-row resolution and conservative common output conventions.

No reference annotation, prediction archive or evaluator is read here. A verified
row/column is necessary for a norm value. A code outside the target span is
context, never a new assertion.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Callable
from functools import cache

from nir_project._engine.source_geometry import enrich as enrich194
from nir_project._engine.source_geometry import norm_number as norm_number
from nir_project.core import pdf_layout as layout
from nir_project.core.grounding import match_words as match_words
from nir_project.core.grounding import nums as nums
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.core.schema import TYPES, validate
from nir_project.data_io import Record, method_input, prediction_record

CODE = re.compile(r"\d{2}-\d{2}-\d{3}-\d{2}")
BASE = re.compile(r"(?:(\d+(?:[.,]\d+)?)\s+)?(м[23²³]?|т|шт\.?|км|кг)")
MATERIAL_CODE = re.compile(r"\d+(?:\.\d+)+(?:-\d+)?")
EMPTY = {"", "-", "–", "—"}
PROJECT = {"п", "П"}
NEG = re.compile(r"запрещ|не допуска|не примен|не использу", re.I)


def proof(doc: str, page: int, start: int, end: int) -> Record:
    return dict(
        doc_id=doc,
        page=page,
        start=start,
        end=end,
        quote=layout.pages()[doc, page][start:end],
        offset_basis="flat",
    )


def row_owner(row: Record, chunk: Record) -> Record | None:
    loc = row.get("text_locator")
    if not loc:
        return None
    a, b = loc["start"] + chunk["start"], loc["start"] + chunk["end"]
    found = [
        r
        for r in layout.snapshot()["pages"]
        .get(f"{loc['doc_id']}:{loc['page']}", {})
        .get("rows", [])
        if r["kind"] == chunk["kind"]
        and r.get("table_id") == chunk.get("table_id")
        and r["start"] <= a < b <= r["end"]
    ]
    return found[0] if len(found) == 1 else None


@cache
def declaration(doc: str, page: int, row_start: int, code: str) -> Record:
    """Look backward within the current normative table, never another norm.

    The flattened source is used only for headings, not column assignment.
    Return proof including literal variant and enclosing heading.
    """
    prefix = code[:-3]
    # The table title and declaration can start on an earlier page.
    parts = [
        (p, layout.pages()[doc, p] if p < page else layout.pages()[doc, p][:row_start])
        for p in range(1, page + 1)
        if (doc, p) in layout.pages()
    ]
    joined = "\n".join(t for _, t in parts)
    last_table = list(re.finditer(r"Таблица ГЭСН\s+(\d{2}-\d{2}-\d{3})", joined))
    if not last_table or last_table[-1][1] != prefix:
        return {}
    begin = last_table[-1].start()
    rest = joined[begin:]
    marker = re.search(r"Измеритель\s*:", rest, re.I)
    if not marker:
        return {}
    start = begin + marker.end()
    header = re.search(r"Код ресурса", joined[start:], re.I)
    if not header:
        return {}
    region = joined[start : start + header.start()]
    hits = list(re.finditer(r"(?<!\d)" + re.escape(code) + r"(?!\d)", region))
    # Multi-base clauses can mention the same code. The declaration is last.
    if not hits:
        return {}
    hit = hits[-1]
    absolute = start + hit.start()
    prev = region[: hit.start()]
    headings = list(re.finditer(r"(?<!\w)([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁа-яё-]+){1,14})\s*:", prev))
    heading = headings[-1][1] if headings else None
    after = region[hit.end() :]
    next_code = CODE.search(after)
    if next_code:
        after = after[: next_code.start()]
    # Remove a heading of a *following* variant family, not its preceding text.
    upcoming = re.search(r"\s+[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁа-яё-]+){1,14}\s*:\s*$", after)
    if upcoming:
        after = after[: upcoming.start()]
    variant = " ".join(after.split()).strip(" :;")

    # Map positions back into a single page for reproducible heading proof.
    def locate(pos: int, length: int) -> Record | None:
        offset = 0
        for p, t in parts:
            if offset <= pos and pos + length <= offset + len(t):
                return proof(doc, p, pos - offset, pos - offset + length)
            offset += len(t) + 1
        return None

    result = {
        "declaration_code": locate(absolute, len(code)),
        "variant_source": variant,
        "table_preamble": joined[begin:start],
    }
    # The base immediately follows Измеритель. A parenthesized code range is
    # a selector, not another declaration. Only literal, unique matches.
    unit_match = re.match(r"\s*((?:\d+(?:[.,]\d+)?\s+)?(?:м[23²³]?|т|шт\.?|км|кг))(?=\s|$)", region)
    if unit_match:
        first = unit_match[1]
        tail = region[unit_match.end() :].lstrip()
        if not tail.startswith("("):
            result["base_source"] = first
            result["base_locator"] = locate(start + unit_match.start(1), len(first))
        else:
            pattern = re.compile(
                r"((?:\d+(?:[.,]\d+)?\s+)?(?:м[23²³]?|т|шт\.?|км|кг))\s*\((норм[^)]*)\)", re.I
            )
            candidates = []
            offset = unit_match.start(1)
            for m in pattern.finditer(region, offset):
                if region[offset : m.start()].strip(" ;"):
                    break
                references = CODE.findall(m[2])
                applies = code in references
                if len(references) == 2 and re.search(r"\bпо\b", m[2], re.I):
                    applies = (
                        references[0][:-3] == code[:-3] == references[1][:-3]
                        and references[0] <= code <= references[1]
                    )
                if applies:
                    candidates.append((m[1], locate(start + m.start(1), len(m[1]))))
                offset = m.end()
            if len(candidates) == 1:
                result["base_source"], result["base_locator"] = candidates[0]
    if heading:
        h = headings[-1]
        loc = locate(start + h.start(1), len(heading))
        if loc:
            result.update(group_heading=heading, group_locator=loc)
    # Retain exact source spans, not inferred dates or external evidence.
    return result


def base_value(text: str | None) -> tuple[None | float | int, str | None] | tuple[None, None]:
    m = BASE.fullmatch((text or "").strip())
    if not m:
        return None, None
    return norm_number(m[1]) if m[1] else 1, normalize_unit(m[2])


def canonical_work(title: str, variant: str, group: str | None = None) -> str | None:
    """Action/object name; selected norm code separately identifies its variant.

    Productive masonry grammar, not norm-code/fragment-specific lookup.
    Dimensions and complexity stay in the literal variant metadata.
    Unknown forms stay literal rather than being generalized to all masonry.
    """
    title = layout.clean(title or "").strip(" :;,.").lower()
    variant = layout.clean(variant or "").strip(" :;,.").lower()
    group = layout.clean(group or "").strip(" :;,.").lower()
    if not title or not variant:
        return None
    # A full variant name takes precedence over a table-level multi-work title.
    full = (
        variant
        if re.match(
            r"^(кладка|армирование|устройство|установка|монтаж|крепление|расшивка|заполнение|разборка)\b",
            variant,
        )
        else ""
    )
    src = full or group or title
    # Qualifiers apply only to the same masonry object. Don't let a following
    # clause about another structure change the object type.
    if re.match(r"^кладка\b", src) and (object_match := re.search(r"\b(стен|перегородок)\b", src)):
        obj = object_match[1]
        has_brick = bool(re.search(r"кирпич", src))
        if has_brick and not re.search(r"приям|канал|блок|камн|облицов", src):
            # Two productive independent adjective slots.
            mod = src + " " + variant
            reinforced = re.search(r"\b(неармированн\w*|армированн\w*)\b", mod)
            side = re.search(r"\b(наружн\w*|внутренн\w*)\b", mod)
            words = ["кладка"]
            if reinforced:
                words.append("неармированных" if reinforced[1].startswith("не") else "армированных")
            if side:
                words.append("наружных" if side[1].startswith("наруж") else "внутренних")
            words.extend(("кирпичных", obj))
            return " ".join(words)
    # Avoid an inherited group if the code itself declares a separate work.
    if full:
        return full
    if group and re.match(
        r"^(?:кладка|армирование|устройство|установка|монтаж|крепление|расшивка|заполнение)\b",
        group,
    ):
        return group if variant.startswith("при ") else group + " — " + variant
    return title if name_form(title) == name_form(variant) else title + " — " + variant


def canonical_resource(raw: str, kind: str) -> str:
    """Nominative catalogue forms; keep specifications, model and capacity."""
    s = layout.clean(raw).strip(" ,;").lower()
    if kind == "norm" and re.fullmatch(r"средний разряд работы\s+\d+(?:[.,]\d+)?", s):
        return "затраты труда"
    if kind == "norm" and re.fullmatch(r"затраты труда (?:рабочих|строителей)", s):
        return "затраты труда"
    # Common productive catalogue plural of compound mortar names and cranes.
    s = re.sub(r"^растворы\s+([а-яё-]+)ые(?=\s|,|$)", r"раствор \1ый", s)
    s = re.sub(r"^краны\s+([а-яё-]+)ые(?=\s|,|$)", r"кран \1ый", s)
    s = re.sub(r"^краны\s+([а-яё-]+)ие(?=\s|,|$)", r"кран \1ий", s)
    # Capacity is a name specification, never a resource count.
    s = re.sub(
        r"^((?:кран|автомобиль)\b[^,]*),\s*грузопод[ъь][её]мность\s+", r"\1 грузоподъемностью ", s
    )
    return s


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
    if "unit:degree_unknown" in incomplete:
        return {"status": "unresolved_unit"}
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
            if candidate == raw_name or (
                candidate.startswith(raw_name)
                and raw_name.endswith(",")
                and re.match(
                    r"^(?:диаметр|длина|ширина|толщина|высота|марка|класс|сорт|тип)\b", tail, re.I
                )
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
    if (
        not title
        or not variant
        or not declared.get("declaration_code")
        or name_form(variant) != name_form(declared.get("variant_source", ""))
        or name_form(title) not in name_form(declared.get("table_preamble", ""))
    ):
        return {"status": "unresolved_work"}
    work = canonical_work(title, variant, declared.get("group_heading"))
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
        resource_name=canonical_resource(raw_name, kind),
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


def segments(row: Record, scoped: Callable[[Record], list[Record]]) -> list[Record]:
    row = method_input(row)
    chunks = enrich194(row, scoped(row))
    for chunk in chunks:
        if chunk["kind"] != "gesn_norm":
            continue
        d = norm_details(row, chunk)
        chunk["v195_norm"] = d
        c = chunk["content"]
        if d["status"] == "verified":
            # Compact prompt evidence shared by all methods; provenance stays
            # in the chunk, not in every request. No predicted edges supplied.
            c["norm_selection"].update(
                status="verified_column",
                work_scope=d["work_name"],
                group_heading=d.get("group_heading"),
                resource_code_context=d["resource_code"],
                resource_name=d["literal_resource_name"],
                base=d["base"],
                resource_unit=d["unit"],
                value=d["value"],
            )
            c["cells"]["resource_name"] = d["literal_resource_name"]
            # Keep incomplete_columns intact: outside-span code is context.
        else:
            c.setdefault("norm_selection", {})["status"] = d["status"]
    return chunks


def same_entity(a: str | None, b: str | None) -> bool:
    """Bidirectional lexical check; numeric qualifiers cannot be invented."""
    if not a or not b:
        return False
    if name_form(a) == name_form(b):
        return True
    return match_words(a, b) and match_words(b, a) and set(nums(a)) == set(nums(b))


def norm_supported(element: Record, kind: str, chunk: Record) -> bool:
    d = chunk.get("v195_norm", {})
    if d.get("status") != "verified":
        return False
    name = element.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    mention = element.get("mention")
    if mention is not None:
        if not isinstance(mention, str) or not mention.strip():
            return False
        sources = [chunk["quote"]]
        if kind == "work":
            sources.extend(d.get(k) or "" for k in ("title", "group_heading", "variant_source"))
        if not any(layout.clean(mention).casefold() in layout.clean(s).casefold() for s in sources):
            return False
    if kind == "work":
        variants = [
            d["work_name"],
            d["title"],
            d.get("group_heading"),
            d["variant_source"],
            d["variant"],
        ]
        # General table title is permitted only as a name for the selected
        # row; final serialization restores the selected scope and norm code.
        return any(same_entity(name, s) for s in variants if s and not s.startswith("при "))
    if kind != d["resource_type"]:
        return False
    if kind == "norm" and name_form(canonical_resource(name, kind)) == name_form(
        d["resource_name"]
    ):
        return True
    return any(same_entity(name, s) for s in (d["resource_name"], d["literal_resource_name"]))


def norm_relation(chunk: Record) -> Record | None:
    d = chunk["v195_norm"]
    if d["status"] != "verified":
        return None
    kind = d["resource_type"]
    rel = dict(
        work=dict(
            name=d["work_name"],
            attributes={"norm_code": d["code"]},
            quantity=d["per_quantity"],
            unit=d["per_unit"],
        ),
        resource=dict(
            name=d["resource_name"],
            type=kind,
            grade=None,
            count=None,
            quantity=d["quantity"],
            unit=d["unit"],
            per_quantity=d["per_quantity"],
            per_unit=d["per_unit"],
        ),
        relation=next(k for k, v in TYPES.items() if v == kind),
        quote=chunk["quote"],
        conditions=None,
        variant_id=None,
        norm_source=copy.deepcopy(d),
    )
    # The scale is the reference work amount, not the actual site volume.
    # Norm selection qualifiers are preserved in norm_source, scoped by code.
    if "average_grade" in d:
        rel["resource"]["average_grade"] = d["average_grade"]
    return rel


def crew_scope(row: Record) -> str | None:
    """Explicit crew heading (context is not itself a resource assertion)."""
    ctx = row.get("context") or ""
    m = re.search(
        r"Работы\s+по\s+возведению\s+([^:;.!?]+?)\s+выполня(?:ет|ют)\s+(?:звено|бригада)\b",
        ctx,
        re.I,
    )
    if m:
        return "возведение " + m[1].strip().lower()
    return None


def scope_crew(row: Record, rel: Record) -> None:
    if rel["resource"]["type"] != "labor" or not crew_scope(row):
        return
    q = rel["quote"]
    if re.search(r"\bразряд\w*\s*(?:[-–—]\s*\d+|\([^)]*\))", q, re.I) and not re.search(
        r"устанавлива|проверя|кладет|кладёт|пода[её]т", q, re.I
    ):
        original = rel["work"]["name"]
        rel["work"]["name"] = crew_scope(row)
        rel["work"]["attributes"] = {}
        rel["work"]["quantity"] = rel["work"]["unit"] = None
        rel["v195_work_scope"] = {"before": original, "source": "explicit_crew_heading"}


def quality_work(row: Record, chunk: Record) -> str | None:
    d = chunk["content"]["cells"]
    incomplete = set(chunk["content"].get("incomplete_columns", []))
    if "parameter" in incomplete or not d.get("parameter"):
        return None
    local = " ".join(d.get(k, "") for k in ("operation", "parameter", "period"))
    # Explicit same-row masonry scope, or a separately stated operation.
    # An unrelated preceding table row cannot supply the work identity.
    if (
        re.search(r"кладк", local, re.I)
        and re.search(r"кирпич", local + " " + (row.get("context") or ""), re.I)
        and not re.search(r"установк\w* перемыч", d.get("operation", ""), re.I)
    ):
        return "контроль качества кирпичной кладки"
    if d.get("operation") and "operation" not in incomplete:
        operation: str = d["operation"]
        return "контроль качества — " + operation.strip().lower()
    return None


def b3_quality(row: Record, chunk: Record) -> list[Record]:
    """Classical lexical extraction restricted to explicit control-role cells."""
    from nir_project.baseline.local_nlp import EQUIPMENT, LABOR, lex_matches

    name = quality_work(row, chunk)
    if not name or NEG.search(chunk["quote"]):
        return []
    d = chunk["content"]["cells"]
    incomplete = set(chunk["content"].get("incomplete_columns", []))
    result = []
    for kind, col, patterns in (
        ("labor", "performers", LABOR + (("геодезист", r"геодезист\w*"),)),
        ("equipment", "method_and_tools", EQUIPMENT + (("рейка", r"рейк[аеиуой]+"),)),
    ):
        if col in incomplete or not d.get(col):
            continue
        # A conditional organization (e.g. laboratory) is not a profession.
        for resource, match in lex_matches(d[col], patterns):
            if kind == "equipment":
                # Preserve a directly adjacent adjectival specification.
                prefix = d[col][: match.start()]
                adjective = re.search(
                    r"\b(стальн(?:ая|ой|ую)|металлическ(?:ая|ой|ую))\s*$", prefix, re.I
                )
                if adjective and adjective[1].lower().endswith("ая"):
                    resource = adjective[1].lower() + " " + resource
            result.append(
                dict(
                    work=dict(name=name, attributes={}, quantity=None, unit=None),
                    relation=next(k for k, v in TYPES.items() if v == kind),
                    resource=dict(
                        name=resource,
                        type=kind,
                        grade=None,
                        count=None,
                        quantity=None,
                        unit=None,
                        per_quantity=None,
                        per_unit=None,
                    ),
                    quote=chunk["quote"],
                    conditions=d.get("period") if "period" not in incomplete else None,
                    variant_id=None,
                    v195_quality_evidence={"role_cell": col, "literal": d[col]},
                )
            )
    return result


def quality_scope(row: Record, rel: Record, chunk: Record) -> None:
    if chunk["kind"] != "quality_control" or NEG.search(chunk["quote"]):
        return
    d = chunk["content"]["cells"]
    role = {"equipment": "method_and_tools", "labor": "performers"}.get(rel["resource"]["type"])
    if (
        not role
        or not re.search(r"контрол|провер|измер|осмотр", rel["work"]["name"], re.I)
        or role in chunk["content"].get("incomplete_columns", [])
    ):
        return
    if not d.get(role) or not match_words(rel["resource"]["name"], d[role]):
        return
    # Period belongs to the verified role, not the object inspected.
    if (
        d.get("period")
        and "period" not in chunk["content"].get("incomplete_columns", [])
        and not rel.get("conditions")
    ):
        rel["conditions"] = d["period"]
        rel["v195_period_source"] = chunk["quote"]


def finalise(row: Record, chunks: list[Record], result: Record, method: str) -> Record:
    """B3 derives norm edges; LLM methods only repair their own matched edges.

    No absent or invalid model response is converted into a successful edge.
    """
    if result is None:
        return None
    out = copy.deepcopy(result)
    rels = []
    audit = []
    norms = [c for c in chunks if c["kind"] == "gesn_norm"]
    matched = set()
    quality_candidates = {
        c["span"]: b3_quality(row, c)
        for c in chunks
        if method == "B3" and c["kind"] == "quality_control"
    }
    for rel in out.get("relations", []):
        overlaps = [c for c in norms if rel["quote"] in c["quote"] or c["quote"] in rel["quote"]]
        if overlaps:
            if method == "B3":
                continue
            if len(overlaps) == 1:
                c = overlaps[0]
                if norm_supported(rel["work"], "work", c) and norm_supported(
                    rel["resource"], rel["resource"]["type"], c
                ):
                    if c["span"] not in matched:
                        fixed = norm_relation(c)
                        assert fixed is not None, "Verified norm row must yield a relation"
                        # Keep original candidate for reproducibility, not as a second edge.
                        fixed["v195_model_relation"] = rel
                        rels.append(fixed)
                        matched.add(c["span"])
                        audit.append({"span": c["span"], "action": "source_normalized_model_edge"})
                    else:
                        audit.append({"span": c["span"], "action": "duplicate_norm_edge"})
                    continue
            # A row associated with a different object or unverified quantity
            # cannot be treated as a supported norm relation.
            audit.append({"action": "unresolved_model_norm_edge", "relation": rel})
            continue
        # Structured quality rows with positive role evidence supersede only
        # baseline predictions in that same row, never unrelated prose.
        if method == "B3" and any(
            quality_candidates.get(c["span"]) and rel["quote"] in c["quote"] for c in chunks
        ):
            continue
        scope_crew(row, rel)
        owners = [c for c in chunks if rel["quote"] in c["quote"]]
        if len(owners) == 1:
            quality_scope(row, rel, owners[0])
        rels.append(rel)
    if method == "B3":
        for candidates in quality_candidates.values():
            rels.extend(candidates)
        for c in norms:
            x = norm_relation(c)
            if x:
                rels.append(x)
                matched.add(c["span"])
    validate(rels, row["text"])
    prior_locators = [copy.deepcopy(r.get("evidence_locator")) for r in rels]
    out.update(prediction_record(row, rels))
    src_loc = row.get("text_locator")
    for rel, prior in zip(rels, prior_locators, strict=True):
        candidate = rel.get("norm_source", {}).get("row_locator") or prior
        if (
            candidate
            and src_loc
            and (
                candidate["doc_id"] == src_loc["doc_id"]
                and candidate["page"] == src_loc["page"]
                and src_loc["start"] <= candidate["start"] < candidate["end"] <= src_loc["end"]
                and row["text"][
                    candidate["start"] - src_loc["start"] : candidate["end"] - src_loc["start"]
                ]
                == rel["quote"]
            )
        ):
            rel["evidence_locator"] = candidate
    out["v195_source_audit"] = audit
    out["v195_norm_statuses"] = dict(Counter(c["v195_norm"]["status"] for c in norms))
    if norms:
        unresolved = any(
            c["v195_norm"]["status"] not in {"verified", "blank_selected"} for c in norms
        )
        missing = any(
            c["v195_norm"]["status"] == "verified" and c["span"] not in matched for c in norms
        )
        if method == "B3":
            out["status"] = "partial" if unresolved else "ok" if rels else "empty"
            # A source limitation is semantic, not a retryable transport error.
            out["execution_status"] = "completed"
            out["rule_version"] = "v195-source"
        elif out.get("status") != "invalid_response" and (
            unresolved or missing or any(a["action"] == "unresolved_model_norm_edge" for a in audit)
        ):
            out["status"] = "partial"
        out["valid_empty"] = (
            not rels and not unresolved and not missing and out.get("status") == "empty"
        )
    if method == "B3" and not norms:
        out["status"] = "ok" if rels else "empty"
        out["execution_status"] = "completed"
        out["rule_version"] = "v195-source"
    if "semantic_status" in out:
        out["semantic_status"] = out.get("status")
    return out
