"""Conservative source-only event grammar for technical prose and table roles.

An action's patient is not its instrument. Frames attach explicitly named
workers and means to a local operation; no gold, test IDs, model or evaluator.
Unsupported syntax abstains. The same candidate evidence is available to
all model methods; only B3 generates edges from these rules alone.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator
from re import Match
from typing import Any, Unpack

from nir_project._engine.contracts import EdgeOptions
from nir_project._engine.norm_geometry import b3_quality, same_entity
from nir_project.baseline.local_nlp import EQUIPMENT, LABOR, lex_matches
from nir_project.core.normalization import name_form
from nir_project.core.schema import TYPES, validate
from nir_project.data_io import Record

LAB = (
    ("машинист крана", r"машинист\w*\s+кран\w*"),
    ("плотник", r"плотник\w*"),
    ("такелажник", r"такелажник\w*"),
    ("каменщик", r"каменщик\w*"),
) + LABOR
TOOLS = (
    (
        "инвентарные шарнирно-пакетные подмости",
        r"инвентарн\w*\s+шарнирно[-–]пакетн\w*\s+подмост\w*",
    ),
    ("подмости для кладки пилонов", r"подмост\w*\s+для\s+кладки\s+пилонов"),
    ("переходные площадки", r"переходн\w*\s+площадк\w*"),
    ("бортовая машина", r"бортов\w*\s+машин\w*"),
    ("автомобиль-самосвал", r"автомобил\w*[-–]самосвал\w*"),
    ("растворовоз", r"растворовоз\w*"),
    (
        "установка для перемешивания и выдачи раствора",
        r"установк\w*\s+для\s+перемешивания\s+и\s+выдачи\s+раствора",
    ),
    ("инвентарный раздаточный бункер", r"инвентарн\w*\s+раздаточн\w*\s+бункер\w*"),
    ("металлический ящик", r"металлическ\w*\s+ящик\w*"),
    ("лом", r"лом(?:а|ом|ов|ами|ы|у)?"),
    ("лестница", r"лестниц\w*"),
    ("рейка", r"рейк\w*"),
) + EQUIPMENT
NEG = re.compile(r"\b(?:не допуска\w*|запрещ\w*|не использ\w*|не примен\w*)\b", re.I)
REFERENCE = re.compile(r"\b(?:приведен\w*|привед[её]н\w*|указан\w*|см\.)\s+в\s+табл", re.I)
# Generic construction operations, nominalized with genitive patient.
PATIENTS = (
    ("подмостей", r"подмост\w*"),
    ("лесов", r"лес(?:а|ов|ами|ах)"),
    ("опалубки", r"опалубк\w*"),
    ("кирпича", r"кирпич\w*"),
    ("раствора", r"раствор\w*"),
    ("кладки", r"кладк\w*"),
)
# Verbal stems and nominal operations share one frame; restrictions below
# distinguish transport/installation/control/rework from the parent task.
ACTIONS = (
    ("расстроповка", r"\bрасстроп\w*"),
    ("строповка", r"\bстроп\w*"),
    ("установка", r"\b(?:устанавлива\w*|установ(?:к\w*|ить|ят))"),
    ("регулировка", r"\bрегулир\w*"),
    ("проверка", r"\bпровер\w*"),
    ("устранение неисправностей", r"\bустраня\w*\s+неисправност\w*"),
    ("исправление", r"\bисправля\w*"),
    ("подача", r"\b(?:пода[её]т\w*|подают|подач\w*)"),
    ("выгрузка", r"\bвыгружа\w*"),
    ("доставка", r"\b(?:доставк\w*|доставля\w*)"),
)


def is_negative_only(q: str) -> bool:
    # A prohibition cannot erase an independent positive sentence/semicolon.
    return bool(NEG.match(q.strip()) and not re.search(r"[,]|[.!?;]\s+[А-ЯЁа-яё]", q))


def is_reference_only(q: str) -> bool:
    # Forward reference alone is not an assertion. Do not remove a separate
    # positive operation or an explicitly enumerated means in the same span.
    if not REFERENCE.search(q):
        return False
    return bool(
        re.match(r"\s*(?:вариант\w*|перечень|состав|список|номенклатур\w*)\b", q, re.I)
        and not re.search(
            r"\b(?:использу\w*|применя\w*|выполня\w*|доставля\w*|устанавлива\w*)\b", q, re.I
        )
        and not re.search(r"[.!?;]\s+[А-ЯЁа-яё]", q)
    )


def norm(s: str) -> str:
    return name_form(s).strip(" ,.;:")


def condition(q: str) -> str | None:
    # Typed temporal/conditional phrases only (not the action repeated).
    for pattern, value in (
        (r"\b(?:при\s+необходимости|в случае необходимости)\b", "при необходимости"),
        (r"\b(?:в случае отклонени\w*|при отклонени\w*)\b", "при отклонении"),
        (r"\bпо окончании кладки\b", "по окончании кладки"),
        (r"\bпо сигналу\b", "по сигналу"),
    ):
        if re.search(pattern, q, re.I):
            return value
    return None


def period(q: str) -> str:
    # Normalize grammatical filler and notation without deleting the period.
    q = norm(q)
    q = re.sub(r"^после выполнения\s+(?=кажд)", "после ", q)
    return re.sub(r"(?<=\d)\s*м3\b", " м³", q)


def parent_scope(text: str, context: str, *, specificity: bool = True) -> str | None:
    # Require explicit masonry and object; preserve modifiers when present
    # in the actual activity heading, not a random previous sentence.
    s = context + " " + text
    if not re.search(r"кладк\w*", s, re.I) or not re.search(r"кирпич", s, re.I):
        return None
    if re.search(r"перегород", s, re.I) and not re.search(r"\bстен\b", s, re.I):
        return "кладка кирпичных перегородок"
    side = re.findall(
        r"\b(наружн|внутренн)\w*\s+(?:кирпичн\w*\s+)?стен\w*|стен\w*\s+(наружн|внутренн)\w*",
        s,
        re.I,
    )
    sides = {a.lower() or b.lower() for a, b in side}
    if len(sides) != 1:
        return None
    adj = "наружных" if sides == {"наружн"} else "внутренних"
    # Compound title construction: simple/complex is part of named activity.
    complexity = ""
    if specificity:
        m = re.search(
            r"кладк\w*\s+(прост\w*|сложн\w*)\s+(?:наружн\w*|внутренн\w*)\s+(?:кирпичн\w*\s+)?стен",
            context,
            re.I,
        )
        if m:
            complexity = ("простых" if m[1].lower().startswith("прост") else "сложных") + " "
    return "кладка " + complexity + adj + " кирпичных стен"


def grade_roles(q: str, ctx: str = "") -> list[tuple[str, int | None, str]]:
    """Match an expressed subject/role and adjacent grades. Context can
    resolve only an identical numbered role, or an unambiguous pronoun."""
    result: list[tuple[str, int | None, str]] = []
    for name, m in lex_matches(q, LAB):
        tail = q[m.end() :]
        g = re.match(r"\s+(\d+)(?:\s*(?:и|,)\s*(\d+))?\s*(?:-?(?:го|й)\s*)?разряд\w*", tail, re.I)
        role = re.match(r"\s*(?:№|no\.?)\s*(\d+)\b", tail, re.I)
        grades = [int(x) for x in g.groups() if x] if g else [None]
        if role and not g:
            matches = []
            for n, cm in lex_matches(ctx + " " + q, LAB):
                if n != name:
                    continue
                cg = re.match(
                    r"\s+(\d+)\s*разряд\w*\s*\(?(?:№|no\.?)\s*(\d+)\)?",
                    (ctx + " " + q)[cm.end() :],
                    re.I,
                )
                if cg and cg[2] == role[1]:
                    matches.append(int(cg[1]))
            if len(set(matches)) == 1:
                grades = matches[:1]
        # Dative addressee and genitive machine operator are not subjects.
        if re.search(r"(?:у|ам|уся|ов|ом|ами)$", m[0].lower()) or re.search(
            r"\bсигнал\s*$", q[max(0, m.start() - 20) : m.start()], re.I
        ):
            continue
        result.extend((name, x, m[0]) for x in grades)
    result = [item for item in result if item[1] != 0]
    if not result and re.search(r"\bони\b", q, re.I) and ctx:
        prior = grade_roles(ctx)
        if prior and len({n for n, _, _ in prior}) == 1:
            result = prior
    return list(dict.fromkeys(result))


def edge(
    work: str,
    name: str,
    typ: str,
    quote: str,
    *,
    grade: int | None = None,
    count: int | None = None,
    cond: str | None = None,
    variant: str | None = None,
    mention: str | None = None,
) -> Record:
    return dict(
        work=dict(name=work, attributes={}, quantity=None, unit=None),
        resource=dict(
            name=name,
            type=typ,
            grade=grade,
            count=count,
            quantity=None,
            unit=None,
            per_quantity=None,
            per_unit=None,
        ),
        relation=next(k for k, v in TYPES.items() if v == typ),
        quote=quote,
        conditions=cond,
        variant_id=variant,
        v197_role={"mention": mention or name, "frame": work},
    )


def dimensioned(name: str, prefix: str) -> str:
    """Preserve adjacent metric specifications for any tool."""
    length = re.search(
        r"\b((?:\d+(?:[.,]\d+)?\s*[-–]?\s*(?:х[- ]*)?|[а-яё]+)метров)"
        r"(?:ая|ой|ую|ые|ыми|ым|ый|ое)\s*$",
        prefix,
        re.I,
    )
    if not length:
        return name
    stem = length[1].lower()
    return name + " " + stem + ("ая" if name.endswith(("а", "я")) else "ый")


def tool_names(text: str) -> Iterator[tuple[Any, Match[str], str]]:
    for name, m in lex_matches(text, TOOLS):
        name = dimensioned(name, text[: m.start()])
        cap = re.match(r"\s+вместимостью\s+(\d+(?:[,.]\d+)?)\s*(м[3³]|л)\b", text[m.end() :], re.I)
        if cap:
            name += " вместимостью " + cap[1].replace(".", ",") + " " + cap[2].replace("м3", "м³")
        yield name, m, m[0]


def prose_frames(row: Record) -> tuple[bool, list[Record]]:
    """Never bind different subjects or cargo through a clause boundary."""
    text = row["text"]
    parts = re.split(r"(?<=[.!?;])\s+(?=[А-ЯЁа-яё])|,\s+(?:а|но|зато)\s+", text)
    if len(parts) == 1:
        return clause(row)
    results = []
    complete = True
    for part in parts:
        ok, edges = clause(dict(row, text=part))
        complete &= ok
        results.extend(edges)
    return complete, results


def clause(row: Record) -> tuple[bool, list[Record]]:
    q = row["text"]
    ctx = row.get("context") or ""
    result = []

    def add(work: str, name: str, typ: str, **kw: Unpack[EdgeOptions]) -> None:
        if work and name:
            if typ == "labor" and "count" not in kw:
                literal = kw.get("mention") or ""
                if literal:
                    m = re.search(
                        r"(?<!\w)([1-9]\d*|один|одна|два|две|три|четыре)\s+"
                        + re.escape(literal)
                        + r"(?!\w)",
                        q,
                        re.I,
                    )
                    if m:
                        words = {"один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4}
                        kw["count"] = int(m[1]) if m[1].isdigit() else words[m[1].lower()]
            r = edge(work, name, typ, q, **kw)
            if work == parent_scope(q, ctx) and re.search(r"\bс расшивкой швов\b", ctx, re.I):
                r["work"]["attributes"]["finish"] = "расшивка швов"
            result.append(r)

    if is_reference_only(q) or is_negative_only(q):
        return True, []
    if NEG.search(q):
        return False, []
    object_text = re.sub(
        r"\b(?:кирпичн\w+\s+кладк\w*|кладк\w*\s+из\s+кирпича)\b", "кладка", q, flags=re.I
    )
    objects_found = {n for n, p in PATIENTS if re.search(r"\b" + p + r"\b", object_text, re.I)}
    # Never choose between competing objects by dictionary order.
    if len(objects_found) > 1 and not re.search(r"\b(?:использу|применя)", q, re.I):
        return False, []
    parent = parent_scope(q, ctx)
    # Explicit use statement, including a colon followed by local conditional means.
    use = re.search(r"\b(?:использу\w*|применя\w*)\b", q, re.I)
    if (
        use
        and parent
        and re.search(
            r"\b(?:при производстве|при выполнении)\s+кирпичной\s+кладки"
            r"|\bпри кладке\s+(?:кирпичных\s+)?стен",
            q[: use.start()],
            re.I,
        )
        and not re.search(r"\b(?:не только|одновременно)\b", q, re.I)
    ):
        # A local work purpose after a colon can restrict the following tools.
        zone = re.search(r"\b(в зоне\s+[^:;,.–—]+?)(?=\s+[-–—])", q, re.I)
        for n, m, raw in tool_names(q[use.end() :]):
            pos = use.end() + m.start()
            add(
                parent,
                n,
                "equipment",
                cond=norm(zone[1]) if zone and pos > zone.end() else None,
                mention=raw,
            )
        return bool(result), result
    # Transport: cargo is not consumed by transport. Vehicles/containers
    # are explicit instrumental/locative complements of that operation.
    transport = [
        (a, m)
        for a, p in ACTIONS
        if a in ("доставка", "подача", "выгрузка")
        for m in re.finditer(p, q, re.I)
    ]
    if transport and not re.search(
        r"\b(?:пода[её]т|подают)\s+сигнал|\b(?:только после|после его)\s+перегруз"
        r"|\b(?:подача|доставка)\s+и\s+|\bперемешивание\s*,\s*подача",
        q,
        re.I,
    ):
        if len(transport) > 1 and len({a for a, _ in transport} - {"выгрузка"}) > 1:
            return False, []
        transport.sort(key=lambda x: x[1].start())
        objects = [(n, m) for n, p in PATIENTS for m in re.finditer(r"\b" + p + r"\b", q, re.I)]
        if objects:
            first = transport[0][1]
            # Patient closest to the first predicate; do not use name inside
            # 'машинист крана' as the transported object.
            near = sorted(
                objects,
                key=lambda x: min(abs(x[1].start() - first.end()), abs(first.start() - x[1].end())),
            )
            patient = near[0][0]
            m0 = near[0][1]
            if min(abs(m0.start() - first.end()), abs(first.start() - m0.end())) > 30 or re.search(
                r"\b(?:перемычк\w*|блок\w*|камн\w*|забутк\w*)\b", q, re.I
            ):
                return False, []
            prev = None
            for i, (act, m) in enumerate(transport):
                end = transport[i + 1][1].start() if i + 1 < len(transport) else len(q)
                tail = q[m.end() : end]
                if act == "выгрузка" and prev:
                    patient = prev
                work = act + " " + patient
                if act == "доставка" and re.search(r"\bна объект\b", q[:end], re.I):
                    work += " на объект"
                if act == "подача" and re.search(r"\bна рабочее место\b", tail, re.I):
                    work += " на рабочее место"
                cond = condition(q[: m.start()]) if i == 0 else None
                transport_tools = list(tool_names(tail))
                # Parenthetical designation of immediately preceding unit is
                # an alias, not additional equipment.
                transport_tools = [
                    (n, t, raw)
                    for n, t, raw in transport_tools
                    if not (
                        re.search(r"\([^)]*$", tail[: t.start()])
                        and any(other.end() < t.start() for _, other, _ in transport_tools)
                    )
                ]
                alternative = bool(re.search(r"\bили\b", tail, re.I) and len(transport_tools) == 2)
                for j, (n, _, raw) in enumerate(transport_tools):
                    if name_form(n) == name_form(patient) or (
                        patient == "подмостей" and "подмост" in n
                    ):
                        continue
                    add(
                        work,
                        n,
                        "equipment",
                        cond=cond,
                        mention=raw,
                        variant=f"transport-option-{j + 1}" if alternative else None,
                    )
                for name, g, raw in grade_roles(q[: m.start()]):
                    add(work, name, "labor", grade=g, cond=cond, mention=raw)
                    if name == "машинист крана" and re.search(r"\bкран(?:ом|ами)\b", q, re.I):
                        add(work, "кран", "equipment", cond=cond, mention="крана")
                prev = patient
            if result:
                return True, result
    if transport and not re.search(r"\b(?:пода[её]т|подают)\s+сигнал", q, re.I):
        return False, []
    # Controls, rework and assembly: only explicit action + patient or a
    # pronoun with independently identified context. No object-as-resource.
    acts = [
        (a, m)
        for a, p in ACTIONS
        if a not in ("подача", "доставка", "выгрузка")
        for m in re.finditer(p, q, re.I)
    ]
    if not acts:
        return False, []
    acts.sort(key=lambda x: x[1].start())
    primary_patient: str | None = None
    for p, _pat in PATIENTS:
        if p in objects_found:
            primary_patient = p
            break
    if not primary_patient and re.search(r"\b(?:они|их)\b", q, re.I):
        pts = [p for p, pat in PATIENTS if re.search(r"\b" + pat + r"\b", ctx, re.I)]
        if len(pts) == 1:
            primary_patient = pts[0]
    if not primary_patient:
        return False, []
    roles = grade_roles(q, ctx)
    primary = next(((a, m) for a, m in acts if a != "регулировка"), acts[0])
    # Assembly steps that together result in placement are one operation;
    # explicitly conditional adjustment with a tool remains a distinct action.
    primary_name = primary[0]
    if primary_patient not in {"подмостей", "лесов", "опалубки", "кладки"} or (
        primary_patient == "кладки" and primary_name not in {"проверка", "исправление"}
    ):
        return False, []
    if len({a for a, _ in acts} - {"регулировка", "устранение неисправностей"}) > 1:
        return False, []
    if primary_name == "проверка" and primary_patient == "кладки":
        material = re.search(r"\b(?:кирпичн\w+\s+кладк\w*|кладк\w*\s+из\s+кирпича)\b", q, re.I)
        work = "контроль качества кирпичной кладки" if material else "контроль качества кладки"
    else:
        work = primary_name + " " + primary_patient
    first_cond = condition(q[: primary[1].start()])
    for name, g, raw in roles:
        add(work, name, "labor", grade=g, cond=first_cond, mention=raw)
    for act, _m in acts:
        if act == "устранение неисправностей":
            for name, g, raw in roles:
                add(
                    act + " " + primary_patient,
                    name,
                    "labor",
                    grade=g,
                    cond=condition(q[primary[1].end() :]),
                    mention=raw,
                )
    for n, m, raw in tool_names(q):
        # primary_patient and destination equipment are not automatic tools
        if primary_patient == "подмостей" and "подмост" in n:
            continue
        if primary_patient == "лесов" and n == "леса":
            continue
        if n == "кран" and re.search(r"машинист\w*\s*$", q[: m.start()], re.I):
            continue
        # instrument is used in the corresponding clause or explicit 'при помощи'.
        preceding = q[max(0, m.start() - 65) : m.start()]
        tool_work = work
        cond = first_cond
        if any(a == "регулировка" and a_m.start() < m.start() for a, a_m in acts) and re.search(
            r"при помощи|с помощью", preceding, re.I
        ):
            tool_work = "регулировка " + primary_patient
            cond = condition(q[max(0, m.start() - 120) : m.start()])
        elif not (
            re.search(r"при помощи|с помощью|\bпо\s*$", preceding, re.I)
            or primary_name in ("проверка", "исправление")
            and re.search(r"(?:ом|ой|кой)$", raw, re.I)
        ):
            continue
        add(tool_work, n, "equipment", cond=cond, mention=raw)
    return bool(result), result


def equipment_frame(row: Record, c: Record) -> list[Record]:
    cells = c["content"]["cells"]
    bad = set(c["content"].get("incomplete_columns", []))
    # Generic catalog model/characteristic/quantity columns; leave ordinary
    # equipment lists and unresolved quantities to inherited parser.
    if not all(
        cells.get(k) and k not in bad
        for k in ("characteristics", "model", "quantity", "variant_code")
    ):
        return []
    if not re.search(r"\bвариант\w*|фасет[-–]код", row.get("context") or "", re.I):
        return []
    main = parent_scope(c["quote"], row.get("context") or "", specificity=False)
    if not main:
        return []
    char = cells["characteristics"].strip()
    model = cells["model"].strip()
    if not re.fullmatch(r"[\w.\-/]+", model) or not re.fullmatch(
        r"[1-9]\d*", cells["quantity"].strip()
    ):
        return []
    # Insert model before specification; preserve case as source evidence.
    m = re.match(
        r"(.+?)\s+(грузопод[ъь][её]мностью|мощностью|вместимостью|длиной|высотой)\s+(.+)",
        char,
        re.I,
    )
    name = (
        (m[1].lower() + " " + model + " " + m[2].lower() + " " + m[3])
        if m
        else char.lower() + " " + model
    )
    return [
        edge(
            main,
            name,
            "equipment",
            c["quote"],
            count=int(cells["quantity"]),
            mention=char + " " + model,
            variant="catalog-" + cells["variant_code"],
        )
    ]


def sources(row: Record, chunks: list[Record]) -> tuple[bool, list[Record]]:
    if not chunks or any(c["kind"] == "gesn_norm" for c in chunks):
        return False, []
    if all(c["kind"] in ("prose", "non_assertion") for c in chunks):
        owned, rels = prose_frames(row)
        return owned, rels
    rels = []
    owned = False
    for c in chunks:
        if c["kind"] == "equipment":
            x = equipment_frame(row, c)
            owned = owned or bool(x)
            rels += x
        if c["kind"] == "quality_control":
            # Use explicit columns only; do not overwrite richer prior
            # quality extraction outside the supported dimensional row.
            x = b3_quality(row, c)
            for r in x:
                if r.get("conditions"):
                    r["conditions"] = period(r["conditions"])
                if r["resource"]["type"] == "equipment":
                    cell = c["content"]["cells"].get("method_and_tools", "")
                    literal = r["v195_quality_evidence"]["literal"]
                    if cell.lower().count(literal.lower()) == 1:
                        prefix = cell[: cell.lower().index(literal.lower())]
                        r["resource"]["name"] = dimensioned(r["resource"]["name"], prefix)
            if x:
                rels += x
    return owned, rels


def identity(r: Record) -> str:
    # Full semantic identity, including distinct quantities and alternative groups.
    import json

    return json.dumps(
        [r["work"], r["relation"], r["resource"], r["conditions"], r["variant_id"]],
        sort_keys=True,
        ensure_ascii=False,
    )


def family(n: str) -> str:
    n = norm(n)
    for canon, pat in (
        ("кладка", r"кладк|раскладк|расстил"),
        ("установка", r"установ"),
        ("регулировка", r"регулир"),
        ("контроль", r"контрол|провер"),
        ("строповка", r"^строп"),
        ("расстроповка", r"расстроп"),
        ("исправление", r"исправ"),
        ("устранение", r"устран"),
        ("доставка", r"достав"),
        ("подача", r"пода"),
        ("выгрузка", r"выгруз"),
    ):
        if re.match(pat, n):
            return canon
    return n


def resource_match(a: Record, b: Record) -> bool:
    if a["type"] != b["type"]:
        return False
    x, y = norm(a["name"]), norm(b["name"])
    x = re.sub(r"\s+(?:no\.?|№)\s*\d+$|\s+\d+(?:-го)?\s+разряд\w*$", "", x)
    if a["type"] == "equipment" and re.findall(r"\d+", x) != re.findall(r"\d+", y):
        return False
    if x == y or same_entity(x, y):
        return True
    # Exact domain lexicon match, not arbitrary substring similarity.
    lex = LAB if a["type"] == "labor" else TOOLS if a["type"] == "equipment" else ()
    ax = {n for n, _ in lex_matches(x, lex)}
    by = {n for n, _ in lex_matches(y, lex)}
    return bool(ax and ax == by)


def compatible(r: Record, c: Record) -> bool:
    a, b = r["resource"], c["resource"]
    if not resource_match(a, b):
        return False
    if a.get("grade") is not None and b.get("grade") is not None and a["grade"] != b["grade"]:
        return False
    for field in ("count", "grade"):
        if a.get(field) is not None and a[field] != b.get(field):
            return False
    if r.get("conditions") and norm(r["conditions"]) != norm(c.get("conditions") or ""):
        return False
    left, right = (norm(x["work"]["name"]) for x in (r, c))
    if family(left) != family(right):
        return False

    def objects(text: str) -> set[str]:
        return {
            name for name, pattern in PATIENTS if re.search(r"\b" + pattern + r"\b", text, re.I)
        }

    return left == right or bool(objects(left) and objects(left) == objects(right))


def compatible_work(work: str, c: Record) -> bool:
    return norm(work) == norm(c["work"]["name"])


def finalise(row: Record, chunks: list[Record], result: Record, method: str) -> Record:
    if result is None:
        return None
    row = {k: v for k, v in row.items() if k != "relations"}
    owned, candidates = sources(row, chunks)
    if not candidates and not owned:
        return result
    out = copy.deepcopy(result)
    original = out.get("relations", [])
    # B3 derives only source frames; model methods repair existing edges,
    # never substitute deterministic predictions for failed LLM output.
    rels = []
    audit = []
    candidate_rows = {c["quote"] for c in candidates}
    for r in original:
        local = [c for c in candidates if c["quote"] == r["quote"] or r["quote"] in c["quote"]]
        if method == "B3":
            if owned and all(c["kind"] in ("prose", "non_assertion") for c in chunks):
                continue
            if r["quote"] in candidate_rows and (owned or any(compatible(r, c) for c in local)):
                continue
            if owned and all(c["kind"] == "equipment" and equipment_frame(row, c) for c in chunks):
                continue
            rels.append(r)
            continue
        matches = [c for c in local if compatible(r, c)]
        # Grade expansion requires a real model edge and explicit listed grades.
        if (
            len(matches) > 1
            and r["resource"]["type"] == "labor"
            and r["resource"].get("grade") is None
        ) and (
            len({(c["work"]["name"], c["resource"]["name"], c["conditions"]) for c in matches}) != 1
        ):
            matches = []
        if (
            len(matches) == 1
            or len(matches) > 1
            and r["resource"]["type"] == "labor"
            and len({c["resource"]["grade"] for c in matches}) == len(matches)
        ):
            for c in matches:
                fixed = copy.deepcopy(c)
                # Retain model-supplied values that the grammar does not
                # establish, except IDs/grade/count which must be explicit.
                work_name = fixed["work"]["name"]
                attrs = {**fixed["work"]["attributes"], **r["work"]["attributes"]}
                fixed["work"].update(copy.deepcopy(r["work"]))
                fixed["work"].update(name=work_name, attributes=attrs)
                if r.get("variant_id"):
                    fixed["variant_id"] = r["variant_id"]
                for k in ("quantity", "unit", "per_quantity", "per_unit"):
                    if r["resource"].get(k) is not None:
                        fixed["resource"][k] = r["resource"][k]
                fixed["v197_original"] = r
                rels.append(fixed)
                audit.append({"action": "normalize_evidenced_edge", "work": fixed["work"]["name"]})
            continue
        # Object-as-tool is provable when a named patient is the direct object
        # of installation/transport/control and the frame has another actor.
        rn = norm(r["resource"]["name"])
        wn = norm(r["work"]["name"])
        if (
            any(
                pat in rn and patient in wn
                for patient, pat in (
                    ("подмостей", "подмост"),
                    ("лесов", "леса"),
                    ("опалубки", "опалубк"),
                )
            )
            and family(wn) in {"установка", "подача", "контроль", "строповка", "расстроповка"}
            and r["resource"]["type"] in ("equipment", "material")
            and any(compatible_work(wn, c) for c in local)
        ):
            audit.append({"action": "remove_patient_as_resource", "relation": r})
            continue
        if (
            family(wn) in ("доставка", "подача", "выгрузка")
            and r["resource"]["type"] == "material"
            and any(n in rn and n in wn for n in ("раствор", "кирпич"))
            and any(compatible_work(wn, c) for c in local)
        ):
            audit.append({"action": "remove_transport_cargo", "relation": r})
            continue
        rels.append(r)
    if method == "B3":
        rels.extend(candidates)
    unique = {}
    for rel in rels:
        k = identity(rel)
        if k not in unique:
            unique[k] = rel
    rels = list(unique.values())
    validate(rels, row["text"])
    from nir_project.data_io import prediction_record

    locators = [r.get("evidence_locator") for r in rels]
    out.update(prediction_record(row, rels))
    for rel, loc in zip(rels, locators, strict=False):
        if loc and loc.get("quote") == rel["quote"] and row.get("text_locator"):
            src = row["text_locator"]
            if (
                loc.get("doc_id") == src.get("doc_id")
                and loc.get("page") == src.get("page")
                and src["start"] <= loc.get("start", -1) < loc.get("end", -1) <= src["end"]
                and row["text"][loc["start"] - src["start"] : loc["end"] - src["start"]]
                == rel["quote"]
            ):
                rel["evidence_locator"] = loc
    out["v197_frame_audit"] = audit
    if method == "B3":
        out["status"] = "ok" if rels else "empty"
        out["rule_version"] = "v197-frames"
    elif not rels and candidates:
        out["v197_missing_source_frame_edges"] = len(candidates)
        out["valid_empty"] = False
        if out.get("status") != "invalid_response":
            out["status"] = "partial"
    elif original and not rels:
        out["status"] = "partial"
    if "semantic_status" in out:
        out["semantic_status"] = out["status"]
    return out
