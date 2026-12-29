"""Source-backed operation scopes and card-local worker identities.

Neither annotations nor predictions from other methods determine the hierarchy.
Only literal page offsets, headings and individual worker codes are used.
"""

from __future__ import annotations

# ruff: noqa: E501  # Source grammar patterns are kept legible.
import re
from functools import cache

from nir_project._engine.table_frames import work_fields
from nir_project.core import pdf_layout as layout
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.data_io import Record

DOC = "SRC.LABOR_7353"
CARD = re.compile(r"^\s*\d+\s+(Кладка\s+.*?)\s+1\s+(?:Назначение|Область)", re.I)
ROSTER = re.compile(
    r"каменщик\s+([1-8])\s*разряд[а-яё]*\s*\(\s*[КK]\s*[-–]\s*(\d+)\s*\)"
    r"\s*[-–—]\s*(\d+)\s*чел\.",
    re.I,
)
CODE = re.compile(r"\b[КK]\s*[-–]\s*(\d+)\b", re.I)
# Only explicitly enumerated technique headings, not numbered table rows.
STEP = re.compile(
    r"(?:\b5\.\d+|\b[АБВ]\.)\s+"
    r"((?:Кладка|Раскладка|Распределение|Укладка|Установка|Подача|Натягивание|"
    r"Разравнивание|Расшивка|Подрезка)\s+[^.!?]{3,170}?)"
    r"(?=\s+(?:Каменщик|Кладка ведется|Держа|Для кладки|При кладке|[АБВ]\.)\b|[.!?])",
    re.I,
)
MASONRY = re.compile(
    r"^кладка\s+(?:(?:сложных|простых|наружных|внутренних|кирпичных|глухих|средней|сложности)\s+)*(?:стен|перегородок)\b(?:\s+средней сложности)?"
)
CHILD = re.compile(
    r"^(?:кладк[аи]|укладк[аи]|раскладк[аи]|подрезк[аи]|разравнив|распредел|расстил|осажив|прижим|перемешив|расшивк)"
)
INDEPENDENT = re.compile(
    r"перемыч|подмост|плит|балк|опалуб|арматур|сетк|порядов|шнур|контрол|провер|осмотр|достав|транспорт|разгруз|ремонт|демонтаж"
)
SUBPART = re.compile(r"верст|забутк|ложков|тычков|растворн|постел|шв|кирпич|кам[еня]|раствор")


def proof(page: int, start: int, end: int) -> Record:
    text = layout.pages()[(DOC, page)]
    return {"doc_id": DOC, "page": page, "start": start, "end": end, "text": text[start:end]}


@cache
def cards() -> list[Record]:
    out: list[Record] = []
    for (doc, page), text in sorted(layout.pages().items()):
        if doc != DOC:
            continue
        m = CARD.match(text)
        if not m:
            continue
        title = proof(page, m.start(1), m.end(1))
        roster: dict[str, Record | None] = {}
        for role in ROSTER.finditer(text):
            code = role[2]
            if code in roster:
                # Duplicate identifiers are ambiguous even when grades agree.
                roster[code] = None
                continue
            roster[code] = {
                "grade": int(role[1]),
                "count": int(role[3]),
                "evidence": proof(page, role.start(), role.end()),
            }
        out.append({"page": page, "title": title, "roster": roster})
    return out


def card_scope(row: Record, chunk: Record) -> Record | None:
    loc = row.get("text_locator") or {}
    if loc.get("doc_id") != DOC:
        return None
    page = loc["page"]
    pos = loc["start"] + chunk.get("start", 0)
    candidates = [x for x in cards() if x["page"] <= page]
    if not candidates:
        return None
    card = candidates[-1]
    # At most the current card; stop at the current target offset.
    current = layout.pages().get((DOC, page), "")
    if not current or pos > len(current):
        return None
    fields = work_fields(card["title"]["text"])
    if not fields:
        return None
    # The complete title is retained; dimensional and finish qualifiers are
    # represented as structured fields, not part of the generic operation.
    parent = name_form(fields[0])
    t = MASONRY.match(parent)
    if t:
        parent = t[0]
    # Prefix parsing can leave a source qualification after the noun phrase.
    parent = re.sub(r"\s+$", "", parent)
    steps = []
    for p in range(card["page"], page + 1):
        text = layout.pages().get((DOC, p), "")
        for m in STEP.finditer(text):
            if p == page and m.start() > pos:
                break
            steps.append(proof(p, m.start(1), m.end(1)))
    return {
        "parent": parent,
        "title": card["title"],
        "attributes": fields[1],
        "roster": card["roster"],
        "step": steps[-1] if steps else None,
    }


def set_name(entity: Record, name: str) -> None:
    if entity["name"] != name:
        entity.setdefault("original_name", entity["name"])
        entity["name"] = entity["canonical_name"] = name
        if "action" in entity or "object" in entity:
            entity["action"], _, entity["object"] = name.partition(" ")


def section_scope(row: Record, chunk: Record) -> Record | None:
    """Verified document/section headings, with explicit scope boundaries."""
    loc = row.get("text_locator") or {}
    doc, page = loc.get("doc_id"), loc.get("page")
    if doc not in {"SRC.TK_INNER_380", "SRC.TK_OUTER_3", "SRC.TTK_WALLS"} or not isinstance(
        page, int
    ):
        return None
    pos = loc["start"] + chunk.get("start", 0)
    # A numbered TTK subsection is authoritative until the next numbered
    # subsection, including on a following page. Never use an unrelated title.
    if doc == "SRC.TTK_WALLS":
        last = None
        for p in range(1, page + 1):
            t = layout.pages().get((doc, p), "")
            for m in re.finditer(r"\b5\.([1-9])\.\s+([^.!?]{4,150})", t):
                if p == page and m.start() > pos:
                    break
                last = (p, m)
        if last:
            p, m = last
            name = re.match(
                r"Кладка (наружных несущих стен|внутренних несущих стен и перегородок)\b",
                m[2],
                re.I,
            )
            if name:
                return {
                    "parent": name_form(name[0]),
                    "title": {
                        "doc_id": doc,
                        "page": p,
                        "start": m.start(2),
                        "end": m.start(2) + len(name[0]),
                        "text": name[0],
                    },
                }
        return None
    from nir_project._engine.operation_frames import parent_scope

    for context in row.get("context_locators", []):
        p, a, b = context.get("page"), context.get("start"), context.get("end")
        if (
            context.get("doc_id") != doc
            or not isinstance(p, int)
            or p > page
            or not isinstance(a, int)
            or not isinstance(b, int)
        ):
            continue
        if p == page and b > pos:
            continue
        text = layout.pages().get((doc, p), "")[a:b]
        if text != context.get("quote") or not re.match(r"КИРПИЧНАЯ КЛАДКА", text):
            continue
        title = parent_scope("", text)
        if title:
            return {"parent": title, "title": context}
    return None


def apply(row: Record, chunk: Record, rel: Record) -> None:
    """Retain the detailed step and associate it with the verified card."""
    scope = chunk.get("source_operation_scope") or card_scope(row, chunk)
    work, res = rel["work"], rel["resource"]
    quote = rel["quote"]
    if scope:
        old = name_form(work["name"])
        parent = scope["parent"]
        step = scope["step"]
        work["source_card_title"] = scope["title"]
        if step:
            work["source_section_heading"] = step
        if chunk["kind"] == "labor_graph":
            cells = (chunk.get("source_structure") or {}).get("cells", {})
            performer = cells.get("performers", {})
            if performer.get("inside_target"):
                work["source_graph_roster"] = [
                    {"code": code, **scope["roster"][code]}
                    for code in sorted(set(CODE.findall(performer["text"])))
                    if scope["roster"].get(code)
                ]
            work["source_graph_columns"] = {
                k: cells[k]
                for k in ("operation", "duration_min", "labor_cost_person_min")
                if k in cells and cells[k].get("inside_target")
            }
        if res["type"] == "labor" and re.search(r"каменщик", res["name"], re.I):
            # Match the role in the actual evidence, not the page as a whole.
            performer = (chunk.get("source_structure") or {}).get("cells", {}).get("performers", {})
            role_text = performer["text"] if performer.get("inside_target") else quote
            codes = set(CODE.findall(role_text))
            own = set(CODE.findall(res["name"]))
            if own:
                codes &= own
            if len(codes) == 1:
                entry = scope["roster"].get(next(iter(codes)))
                if entry and re.search(r"каменщик", role_text, re.I):
                    # A general profession relation is not automatically
                    # an individually identified worker. Preserve the roster
                    # grade as context unless the edge names that code or a
                    # physical performers cell identifies the only worker.
                    res["source_roster_grade"] = entry["grade"]
                    if own or (
                        performer.get("inside_target") and len(CODE.findall(role_text)) == 1
                    ):
                        res["grade"] = entry["grade"]
                    # Roster size and participants in a particular operation
                    # are not the same measure. Keep roster count separately.
                    res["source_roster_count"] = entry["count"]
                    if own and res.get("count") is None:
                        res["count"] = entry["count"]
                    rel["source_crew_evidence"] = entry["evidence"]
                    rel["source_worker_code"] = next(iter(codes))
                    if own:
                        set_name(res, "каменщик")
        # Graph rows are explicitly independently timed operations. Never
        # collapse those into the card title. The prose technique section has
        # a hierarchy: masonry substeps facilitate the enclosing operation.
        if (
            chunk["kind"] == "prose"
            and step
            and MASONRY.match(parent)
            and CHILD.match(old)
            and old != parent
            and SUBPART.search(old)
            and not INDEPENDENT.search(old)
            and not INDEPENDENT.search(step["text"])
            and re.search(r"кладк|верст|забутк|шв", step["text"], re.I)
            and res["type"] in {"labor", "material", "equipment"}
            and (match_words(res["name"], quote) or rel.get("source_worker_code"))
        ):
            work.setdefault("source_operation_detail", work["name"])
            work["parent_work"] = parent
            # A named section operation is independently represented in the
            # source; only unnamed technique details are promoted.
            if not match_words(old, step["text"]):
                set_name(work, parent)
            # Card-level characteristics are retained as scope metadata.
            # Do not silently overwrite attributes of a specific substep.
            work["source_parent_attributes"] = scope["attributes"]
    section = section_scope(row, chunk)
    if section and chunk["kind"] == "prose" and res["type"] in {"labor", "equipment", "material"}:
        old = name_form(work["name"])
        if (
            match_words(res["name"], quote)
            and (CHILD.match(old) or old.startswith("кирпичная кладка"))
            and not INDEPENDENT.search(old)
        ):
            work["source_section_scope"] = section["title"]
            work["source_parent_scope"] = section["parent"]
            # Generic labels may inherit the precise wall type; explicit
            # partitions, wall side, or independent actions remain intact.
            if (
                old in {"кладка", "кладка стен", "кладка кирпича", "кирпичная кладка"}
                and re.search(r"кладк", quote, re.I)
                and not re.search(r"перегород|столб|простен|перемыч", quote, re.I)
            ):
                work.setdefault("source_operation_detail", work["name"])
                set_name(work, section["parent"])
    # The physical operation column is the boundary for timed steps.
    if chunk["kind"] in {"labor_graph", "labor_norm", "work_volume"}:
        cell = (chunk.get("source_structure") or {}).get("cells", {}).get("operation", {})
        if cell.get("inside_target"):
            fields = work_fields(cell["text"])
            if fields and not re.search(r"то же|,| и ", fields[0], re.I):
                old = name_form(work["name"])
                if old == name_form(fields[0]) or (
                    match_words(old, fields[0]) and match_words(fields[0], old)
                ):
                    work["source_operation_column"] = cell
                    set_name(work, fields[0])
    # An explicit operation in passive/inverted prose can be nominalized
    # without inventing a different object or conflating adjacent actions.
    if chunk["kind"] == "prose" and res["type"] in {"labor", "equipment", "material"}:
        strengthening = re.search(
            r"несущую способность ((?:кирпичных |каменных )?(?:столбов|простенков))\s+временно усиливают",
            quote,
            re.I,
        )
        if (
            strengthening
            and re.search(r"усил", work["name"], re.I)
            and match_words(strengthening[1], work["name"])
            and match_words(res["name"], quote)
        ):
            work.setdefault("source_operation_detail", work["name"])
            set_name(work, "временное усиление " + name_form(strengthening[1]))
        # Explicit enumerations establish a parent-child graph but do not
        # make installation, dismantling or support work interchangeable.
        loc = row.get("text_locator") or {}
        page_text = layout.pages().get((str(loc.get("doc_id", "")), int(loc.get("page") or 0)), "")
        q_start = loc.get("start", 0) + chunk.get("start", 0)
        q_end = loc.get("start", 0) + chunk.get("end", 0)
        for parent in re.finditer(
            r"([^.!?;]{5,160}?)\s+устраиваются в следующем порядке\s*:", page_text, re.I
        ):
            tail = page_text[parent.end() :]
            stop = re.search(r"\.(?=\s+[А-ЯЁ])", tail)
            limit = parent.end() + stop.start() if stop else len(page_text)
            if q_end > parent.end() and q_start < limit and match_words(res["name"], quote):
                title = name_form(parent[1]).strip(" ,")
                if title.startswith("арматурные стержни"):
                    title = "устройство арматурных стержней" + title[len("арматурные стержни") :]
                    work.setdefault("source_operation_detail", work["name"])
                    work["source_parent_scope"] = title
                    work["source_sequence_heading"] = {
                        "doc_id": loc.get("doc_id"),
                        "page": loc.get("page"),
                        "start": parent.start(),
                        "end": parent.end(),
                        "text": parent[0],
                    }
    # Explicit quality-control prose under a verified heading.
    if chunk["kind"] == "prose" and res["type"] == "labor":
        loc = row.get("text_locator") or {}
        page_text = layout.pages().get((str(loc.get("doc_id", "")), int(loc.get("page") or 0)), "")
        pos = loc.get("start", 0) + chunk.get("start", 0)
        headings = list(
            re.finditer(
                r"\b\d+\.\d+\s+Операционный контроль качества работ[^.]{1,140}",
                page_text[:pos],
                re.I,
            )
        )
        if (
            headings
            and re.search(r"следит за|следит также за", quote, re.I)
            and re.search(r"след|наблюден|контрол|провер", work["name"], re.I)
            and match_words(res["name"], quote)
        ):
            h = headings[-1]
            work.setdefault("source_operation_detail", work["name"])
            work["parent_work"] = "операционный контроль качества работ"
            work["source_section_heading"] = {
                "doc_id": loc.get("doc_id"),
                "page": loc.get("page"),
                "start": h.start(),
                "end": h.end(),
                "text": h[0],
            }
            set_name(work, "контроль качества кладки")
    # A verified quality-control period is metadata if it merely says
    # continuous monitoring during work. Discrete frequencies remain fields.
    conditions = rel.get("conditions")
    if not isinstance(conditions, str):
        return
    normalized = canonical_condition(conditions)
    if normalized != conditions:
        rel.setdefault("source_condition_literal", conditions)
        rel["conditions"] = normalized
    if chunk["kind"] == "quality_control" and normalized == "в процессе производства работ":
        period = (chunk.get("content") or {}).get("cells", {}).get("period")
        if isinstance(period, str) and canonical_condition(period) == normalized:
            rel["source_control_period"] = period
            rel["conditions"] = None


def canonical_condition(value: str) -> str:
    """Only whole-expression equivalences, preserving thresholds and polarity."""
    v = name_form(value).strip(" .")
    if re.fullmatch(r"(?:в случае|при)\s+(?:отклонений|отклонения|отклонении)", v):
        return "при отклонении"
    if re.fullmatch(r"(?:в случае|при)\s+необходимости", v):
        return "при необходимости"
    mass = re.fullmatch(
        r"(?:при\s+)?масс[ае]\s+(?:поднимаемого\s+)?груза\s+(до|свыше|не более|не менее)\s+(\d+(?:[,.]\d+)?)\s*(т|кг)",
        v,
    )
    if mass:
        return f"масса груза {mass[1]} {mass[2].replace('.', ',')} {mass[3]}"
    if v == "в процессе производства работ":
        return v
    return value
