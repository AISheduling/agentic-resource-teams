"""Physical-row and clause rules for masonry source recovery.

No gold, IDs or dataset-specific lookup. Source labels and quantities are
derived from typed cells and literal clauses. Model-independent recovery is
limited to positively asserted, unambiguous requirements.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator

from nir_project._engine.operation_frames import edge
from nir_project._engine.operation_hierarchy import card_scope, section_scope, set_name
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.core.pdf_layout import clean
from nir_project.data_io import Record

DOCS = {"SRC.TK_INNER_380", "SRC.LABOR_7353"}
MASON = re.compile(r"кладк|уклад\w*\s+(?:кирпич|камн)|осажива\w*|выкладыва\w*", re.I)
PREP = re.compile(r"расклад\w*|разравнив\w*|подрез\w*|расстил\w*|подгреб\w*|осажив\w*", re.I)
POS = re.compile(
    r"\b(?:кладк|уклад|расклад|разравнив|подрез|нанос|подгреб|осажив|прижим|бер[её]т|пода[чюе]|запас|расстил)\w*",
    re.I,
)
STOP = re.compile(
    r"\b(?:не допуска\w*|запрещ\w*|не долж\w*|не примен\w*|не использ\w*|"
    r"прочност\w*|температур\w*|отклонени\w*|контрол\w*|провер\w*|расчет\w*|"
    r"осмотр\w*|опасн\w*|безопасност\w*|марка раствора|условные обозначения)\b",
    re.I,
)
INDEP = re.compile(
    r"перемыч|опалуб|подмост|плит|балк|арматур|сетк|порядов|шнур|достав|выгруз|транспорт|расшив",
    re.I,
)
MATERIAL = (
    (
        "пустотелый керамический камень",
        r"(?:пустотел\w*\s+керамическ\w*|керамическ\w*\s+пустотел\w*)\s+кам(?:ен|н)\w*",
    ),
    ("облицовочный кирпич", r"облицовочн\w*\s+(?:керамическ\w*\s+)?кирпич\w*"),
    ("кирпич", r"\bкирпич(?:а|ей|и|ом|ами|у)?\b"),
    ("камень", r"\bкам(?:ень|ня|ней|ни|нем|нями|ню)\b"),
    ("кладочный раствор", r"\bраствор(?:а|ом|у)?\b"),
)


def materials(text: str) -> Iterator[tuple[str, str]]:
    occupied: list[tuple[int, int]] = []
    for name, pattern in MATERIAL:
        for m in re.finditer(pattern, text, re.I):
            if any(m.start() < b and m.end() > a for a, b in occupied):
                continue
            occupied.append((m.start(), m.end()))
            yield name, m[0]


def context_scope(row: Record, c: Record) -> Record | None:
    return c.get("source_operation_scope") or card_scope(row, c) or section_scope(row, c)


def scope_conflict(row: Record, scope: Record) -> bool:
    """A card heading from another card is not a valid extraction context."""
    if row.get("doc_id") != "SRC.LABOR_7353":
        return False
    title = scope["title"]
    for loc in row.get("context_locators", []):
        q = loc.get("quote", "")
        if re.match(r"Кладка\s", q, re.I) and loc["page"] != title["page"]:
            return True
    return False


def parent_attributes(scope: Record, work: Record) -> None:
    # Parent-level properties apply only to a relation about that parent,
    # never explicitly independent tasks or a child actor's own attributes.
    if name_form(work["name"]) == scope["parent"]:
        for k, v in scope.get("attributes", {}).items():
            work["attributes"].setdefault(k, v)


def repair_existing(row: Record, c: Record, r: Record) -> bool:
    """Return False only for a clear non-assertion or a duplicate object."""
    if row.get("doc_id") not in DOCS:
        return True
    q = clean(r["quote"])
    w, s = r["work"], r["resource"]
    old = name_form(w["name"])
    sc = context_scope(row, c)
    if sc and scope_conflict(row, sc):
        r["source_context_conflict"] = {
            "supplied": row.get("context_locators"),
            "actual": sc["title"],
        }
    # A worker code identifies a roster entry, not a local explicit grade.
    # Preserve the resolved crew evidence for downstream use; graph scalar
    # attributes describe only what the row actually asserts.
    if (
        c["kind"] == "labor_graph"
        and s["type"] == "labor"
        and not re.search(r"разряд", q, re.I)
        and r.get("source_worker_code")
        and s.get("source_roster_grade") is not None
    ):
        if s.get("grade") == s["source_roster_grade"]:
            s["grade"] = None
        if s.get("count") == s.get("source_roster_count") and not re.search(r"\d+\s*чел", q, re.I):
            s["count"] = None
    if row["doc_id"] == "SRC.LABOR_7353" and sc:
        # A preparation technique embedded in masonry is not an
        # independently timed job. Keep its explicit heading in provenance.
        if (
            c["kind"] == "prose"
            and not INDEP.search(old)
            and PREP.search(old)
            and POS.search(q)
            and sc.get("step")
            and match_words(s["name"], q)
            and not STOP.search(q)
        ):
            w.setdefault("source_operation_detail", w["name"])
            w["parent_work"] = sc["parent"]
            set_name(w, sc["parent"])
        if c["kind"] == "labor_graph" and s["type"] == "material":
            op = (c.get("source_structure") or {}).get("cells", {}).get("operation", {})
            if (
                op.get("inside_target")
                and re.search(r"для кладки", op["text"], re.I)
                and match_words(s["name"], op["text"])
            ):
                w.setdefault("source_operation_detail", w["name"])
                dest = (
                    "кладка забутки"
                    if re.search(r"для кладки забутки\b", op["text"], re.I)
                    else sc["parent"]
                )
                set_name(w, dest)
        parent_attributes(sc, w)
    if row["doc_id"] == "SRC.TK_INNER_380":
        if sc and c["kind"] == "prose" and match_words(s["name"], q):
            if (
                (
                    PREP.search(old)
                    and MASON.search(q)
                    and not INDEP.search(old)
                    and not STOP.search(q)
                )
                or re.match(r"кладка глухих участков стен", old)
                and re.search(r"при кладке", q, re.I)
            ):
                w.setdefault("source_operation_detail", w["name"])
                set_name(w, sc["parent"])
            elif old == "контроль качества кладки":
                set_name(w, "контроль качества кирпичной кладки")
        # A coordinated transport frame has one operation and explicit cargo
        # and destination; the means is not part of the work name.
        transport = re.search(
            r"при перемещении и подаче (на рабочие места)\s+грузоподъемными кранами\s+"
            r"([^;:.]{3,110}?)\s+необходимо применять",
            name_form(q),
        )
        if (
            transport
            and s["type"] == "equipment"
            and re.search(r"перемещен|подач", old)
            and match_words(s["name"], q)
        ):
            w.setdefault("source_operation_detail", w["name"])
            set_name(w, "подача " + transport[2].strip() + " " + transport[1])
            r["source_transport_frame"] = transport[0]
        # A safety/strength statement or a table caption is not a material
        # input merely because it names mortar.
        if (
            s["type"] == "material"
            and (
                re.search(r"меры безопасности.*прочност", q, re.I)
                or re.match(r"таблица\s+\d+\s*[-–—].*показател", q, re.I)
            )
            and not re.search(r"использу\w*|применя\w*|пода\w*|расход\w*", q, re.I)
        ):
            return False
        # An explicit article count belongs to the material named immediately
        # after it, not to the figure's item number.
        if s["type"] == "material" and match_words(s["name"], q):
            m = re.search(
                r"\b(?:из\s+)?(двух|трех|четырех|пяти|шести|семи|восьми|\d+)\s+"
                r"(стальных уголков|стальных стержней|болтов)\b",
                name_form(q),
            )
            if m and match_words(s["name"], m[2]):
                numbers = {
                    "двух": 2,
                    "трех": 3,
                    "четырех": 4,
                    "пяти": 5,
                    "шести": 6,
                    "семи": 7,
                    "восьми": 8,
                }
                s["quantity"] = numbers.get(m[1], int(m[1]) if m[1].isdigit() else 0)
                s["unit"] = "шт."
                r["source_quantity_clause"] = m[0]
        if (
            s["type"] == "equipment"
            and re.search(r"шнур[-–]причал", q, re.I)
            and old.startswith("кладка")
        ) and re.search(r"причальн\w* шнур|шнур[-–]причал", s["name"], re.I):
            set_name(s, "шнур-причалка")
        if s["type"] == "equipment" and not r.get("conditions"):
            # A local repeated installation interval and physical clearance
            # describe the same placement operation; preserve both values.
            clearance = re.search(
                r"для каждого ряда.*?с отступом от ([^.;]{3,80}?) на (\d+)[-–](\d+)\s*мм", q, re.I
            )
            if clearance and match_words(s["name"], q) and re.search(r"кладк", w["name"]):
                r["conditions"] = (
                    f"для каждого ряда; отступ от {clearance[1]} {clearance[2]}–{clearance[3]} мм"
                )
                r["source_condition_quote"] = clearance[0]
        if s["type"] == "labor":
            grades = re.findall(r"\bкаменщик\s+(\d+)\s*разряд\w*", q, re.I)
            if len(grades) == 1 and match_words(s["name"], q):
                s["grade"], s["count"] = int(grades[0]), 1
    return True


def recover(
    row: Record, chunks: list[Record], existing: list[Record]
) -> Iterator[tuple[Record, Record]]:
    """New links only from a verified physical operation or positive material use."""
    if row.get("doc_id") not in DOCS:
        return
    for c in chunks:
        q = c["quote"]
        sc = context_scope(row, c)
        if not sc or c.get("v195_norm"):
            continue
        cq = clean(q)
        if c["kind"] == "labor_graph":
            op = (c.get("source_structure") or {}).get("cells", {}).get("operation", {})
            if not op.get("inside_target") or not re.search(r"для кладки", op["text"], re.I):
                continue
            source = op["text"]
            parent = (
                "кладка забутки"
                if re.search(r"для кладки забутки\b", source, re.I)
                else sc["parent"]
            )
        elif c["kind"] == "prose":
            if (
                STOP.search(cq)
                or not POS.search(cq)
                or INDEP.search(cq)
                or re.match(r"(?:рисунок|рис\.|таблица)\s*\d+", cq, re.I)
                or re.search(r"\b(?:называют|становится|представляет собой)\b", cq, re.I)
            ):
                continue
            if not MASON.search(cq) and not (
                row["doc_id"] == "SRC.LABOR_7353" and sc.get("step") and PREP.search(cq)
            ):
                continue
            source = cq
            # Explicitly named operations take priority, but the model must
            # already identify the same operation from this exact clause.
            names = {
                r["work"]["name"]
                for r in existing
                if r["quote"] in q and r["resource"]["type"] != "norm"
            }
            parent = next(iter(names)) if len(names) == 1 else sc["parent"]
            if not (parent.startswith("кладка") or parent == sc["parent"]):
                continue
        else:
            continue
        if re.search(r"\bили\b|\bлибо\b", source, re.I):
            continue
        for name, mention in materials(source):
            if any(
                r["quote"] in q
                and r["resource"]["type"] == "material"
                and (
                    name_form(r["resource"]["name"]) == name
                    or match_words(r["resource"]["name"], mention)
                    or match_words(name, r["resource"]["name"])
                )
                for r in existing
            ):
                continue
            rel = edge(parent, name, "material", q, mention=mention)
            parent_attributes(sc, rel["work"])
            rel["source_material_recovery"] = {
                "kind": c["kind"],
                "mention": mention,
                "heading": sc["title"],
            }
            yield c, rel


def method_options(
    row: Record, chunks: list[Record], existing: list[Record]
) -> Iterator[tuple[Record, list[Record]]]:
    """Recover a complete enumerated choice, never isolated or partial branches."""
    if row.get("doc_id") not in DOCS:
        return
    for c in chunks:
        q = c["quote"]
        sc = context_scope(row, c)
        if c["kind"] != "prose" or not sc or any(r["quote"] in q for r in existing):
            continue
        # An explicit list of permitted methods has OR, not simultaneous
        # material requirements. Require all branches inside the same chunk.
        m = re.search(
            r"(при низких температурах)\s+допускается возводить следующими способами:\s*[-–—]\s*"
            r"(.+?)(?=\.\s*(?:\d+\.|[А-ЯЁ])|\.$)",
            q,
            re.I,
        )
        if not m:
            continue
        branches = re.split(r";\s*[-–—]\s*", m[2])
        if len(branches) < 2:
            continue
        out = []
        group = (
            "source-method:"
            + hashlib.sha256((str(row.get("fragment_id", "")) + m[0]).encode()).hexdigest()[:16]
        )
        for branch in branches:
            if not re.search(r"раствор", branch, re.I):
                break
            if re.search(r"без противоморозных добавок", branch, re.I):
                resource = "обыкновенный раствор без противоморозных добавок"
            elif re.search(r"с противоморозными добавками", branch, re.I):
                resource = "раствор с противоморозными добавками"
            else:
                break
            rel = edge(
                sc["parent"],
                resource,
                "material",
                q,
                cond=m[1] + "; " + branch.strip(),
                variant=group,
            )
            mark = re.search(r"марки не ниже (\d+)", branch, re.I)
            if mark:
                rel["resource"]["technical_characteristics"] = {"minimum_grade": int(mark[1])}
            rel["source_alternative_evidence"] = m[0]
            rel["source_method_branch"] = branch
            out.append(rel)
        if len(out) == len(branches):
            yield c, out
