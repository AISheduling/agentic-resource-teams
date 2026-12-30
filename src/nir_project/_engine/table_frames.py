"""Role-based lexical extraction, verified row ownership, no reference-data access."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Unpack

from nir_project._engine.contracts import EdgeOptions
from nir_project._engine.norm_details import split_work
from nir_project._engine.norm_geometry import proof
from nir_project._engine.operation_frames import TOOLS, edge, identity, resource_match
from nir_project._engine.table_context import corpus_words, table_maps
from nir_project.baseline.local_nlp import lex_matches
from nir_project.core import pdf_layout as l
from nir_project.core.normalization import normalize_unit
from nir_project.core.schema import validate
from nir_project.data_io import Record, prediction_record

NUMBER = r"\d+(?:[,.]\d+)?"
ACTION = re.compile(
    r"^(?:кладк[ауи]|монтаж|демонтаж|устройств[оа]|установк[аиуе]|разборк[аи]|сняти[ея]|подач[аи]|подъ[её]м|складировани[ея]|креплени[ея]|закреплени[ея]|разметк[аи]|проверк[аи]|контрол[ья]|перелопачивани[ея]|разравнивани[ея]|выгрузк[аи]|перемешивани[ея]|измерени[ея]|очистк[аи]|сбор|удалени[ея]|расстилк[аи]|разбивк[аи]|обработк[аи]|подготовк[аи]|[а-яё]{4,}(?:ание|ения|ение|ания|ировка|ировки|овка|овки))\b",
    re.I,
)
TOOLS_EXTRA = (
    ("шнековый перегружатель", r"шнеков\w*\s+перегружател\w*"),
    ("предохранительный пояс", r"предохранительн\w*\s+пояс\w*"),
    ("деревянный шаблон", r"(?:деревянн\w*\s+шаблон\w*|шаблон\w*\s+деревянн\w*)"),
    ("маячный клин", r"маячн\w*\s+клин\w*"),
    ("двусторонние подкосы", r"двусторонн\w*\s+подкос\w*"),
    ("подкос", r"подкос\w*"),
    ("геодезическая исполнительная схема", r"геодезическ\w*\s+исполнительн\w*\s+схем\w*"),
    ("исполнительная схема", r"исполнительн\w*\s+схем\w*"),
    ("стальной метр", r"стальн\w*\s+метр\w*"),
    ("железобетонная плита", r"железобетонн\w*\s+плит\w*"),
    ("лопата растворная", r"лопат\w*\s+растворн\w*"),
) + TOOLS
# A physical narrow cell can break a word at the right boundary without a
# printed hyphen. Prefer attested full words; productive endings are accepted
# only where both physical line position and a rare left fragment support it.
SUFFIX = re.compile(
    r"(?:[аеиоуыьймв]|во|ны|ни|нный|нными|ьными|ьный|ька|ьки|ькой|нова|нов|овка|овы|ателя|атель|атели|ателей|еских|еский|еская|ского|ого|ого|ыми|ами|ями|стью|мого|ины|ения|ание|остью|итель|тельный|тельная|тельной)$",
    re.I,
)


def wrap(cell: Record) -> tuple[str, list[Record]]:
    freq = corpus_words()
    ws = cell["words"]
    out = []
    edits = []
    i = 0
    while i < len(ws):
        a = ws[i]
        x = a["text"]
        if i + 1 < len(ws):
            b = ws[i + 1]
            y = b["text"]
            xf = x.casefold().replace("ё", "е")
            yf = y.casefold().replace("ё", "е")
            # Two words on consecutive lines, left word fills its physical
            # column; not arbitrary concatenation of rare adjacent words.
            width = cell["bbox"][2] - cell["bbox"][0]
            physical = (
                0 < b["bbox"][1] - a["bbox"][1] < 19
                and b["bbox"][1] - a["bbox"][1] > 3
                and b["bbox"][0] - cell["bbox"][0] < max(10, width * 0.25)
                and cell["bbox"][2] - a["bbox"][2] < max(5, width * 0.15)
            )
            if (
                physical
                and re.fullmatch(r"[а-яё]{4,}", x, re.I)
                and re.fullmatch(r"[а-яё]{1,9}", y, re.I)
                and (
                    (freq[xf + yf] >= 1 and freq[xf] <= 4 and freq[xf + yf] >= freq[xf])
                    or (
                        freq[xf] <= 2
                        and SUFFIX.fullmatch(y)
                        and (
                            freq[yf] <= 3
                            or (len(y) == 1 and freq[xf + yf] > 0)
                            or (len(y) == 1 and not re.fullmatch(r"[аеиоуыьй]", x[-1], re.I))
                        )
                    )
                )
            ):
                out.append(x + y)
                edits.append(
                    {"start": a["start"], "end": b["end"], "from": x + " " + y, "to": x + y}
                )
                i += 2
                continue
        out.append(x)
        i += 1
    return l.clean(" ".join(out)), edits


def operation(s: str) -> str | None:
    s = l.clean(s).strip(" .,:;–—-").lower()
    s = re.sub(r"^для\s+", "", s)
    # Productive nominal case conversion, not truncating object specification.
    s = re.sub(r"^кладку\b", "кладка", s)
    s = re.sub(r"^([а-яё]{3,})(?:ки|ке|ку)\b", r"\1ка", s)
    s = re.sub(r"^([а-яё]{3,})(?:ния|нию)\b", r"\1ние", s)
    s = re.sub(r"^([а-яё]{3,})(?:тия|тию)\b", r"\1тие", s)
    s = re.sub(r"^([а-яё]{3,})(?:ства|ству)\b", r"\1ство", s)
    return s if ACTION.match(s) else None


def work_fields(s: str) -> tuple[str, Record, str | None, Record] | None:
    operation_label = operation(s)
    if not operation_label:
        return None
    s = operation_label
    name, attrs, condition = split_work(s)
    specification = {}
    if name.startswith("кладка "):
        # The construction material and finish are not a second work.
        # Keep the entire specification in provenance; only properties
        # defined by the common contract enter work.attributes.
        m = re.search(r"\s+из\s+(.+)$", name, re.I)
        if m and re.search(
            r"\b(?:стен\w*|перегород\w*|столб\w*|конструкц\w*|свод\w*)\b", name[: m.start()], re.I
        ):
            specification["construction_material"] = m[1]
            name = name[: m.start()].strip()
        if re.search(r"\bармированн\w*\b|\bармирован\w*\s+металлическ\w*\s+сетк", s, re.I):
            attrs["reinforced"] = True
            name = re.sub(r"\bармированн\w*\s+", "", name, count=1)
        if re.search(r"\bс\s+расшивкой\s+швов\b", s, re.I):
            attrs["finish"] = "расшивка швов"
            name = re.sub(r"\s+с\s+расшивкой\s+швов\b", "", name)
        # Relative thickness is a source characteristic, not an inferred mm.
        t = re.search(r"\s+(?:толщиной\s+)?в\s+(" + NUMBER + r")\s+кирпич(?:а|ей)?\b", name, re.I)
        if t:
            specification["thickness_in_bricks"] = t[0].strip()
            name = (name[: t.start()] + " " + name[t.end() :]).strip()
    elif re.search(r"\bармированн\w*\b", name):
        attrs["reinforced"] = True
    return l.clean(name).lower(), attrs, condition, {"literal_work": s, **specification}


def make(
    work: tuple[str, Record, str | None, Record] | None,
    resource: str,
    typ: str,
    quote: str,
    **kw: Unpack[EdgeOptions],
) -> Record:
    if not work or not resource:
        raise ValueError("A relation needs a verified work and resource label")
    name, attrs, condition, specification = work
    kw.setdefault("cond", condition)
    e = edge(name, resource, typ, quote, **kw)
    e["work"]["attributes"] = attrs.copy()
    e["v199_work_source"] = specification.copy()
    return e


def number(s: object) -> float | None:
    if not isinstance(s, str) or not re.fullmatch(NUMBER, s.strip()):
        return None
    q = float(s.replace(",", "."))
    return q if q > 0 else None


def material_name(s: str) -> tuple[str, str | None]:
    # Regulatory identifier is separate from the literal material descriptor.
    m = re.search(r"\s+(?:ГОСТ|ТУ)\s+.+$", s, re.I)
    label = s[: m.start()] if m else s
    return label.lower().strip(), m[0].strip() if m else None


def material_scope(
    row: Record, raw: Record
) -> tuple[tuple[str, Record, str | None, Record], float, str | None, Record] | None:
    loc = row.get("text_locator", {})
    page = l.pages().get((loc.get("doc_id"), loc.get("page")), "")
    preceding = page[: raw["start"]]
    h = list(
        re.finditer(
            r"Расход материалов\s+на\s+(" + NUMBER + r")?\s*(м[23²³]|шт\.?|т|кг)\s+кладки",
            preceding,
            re.I,
        )
    )
    if not h:
        return None
    last = h[-1]
    # Prefer the verified heading of this very card; never choose a distant
    # operation from an unrelated paragraph.
    title = re.match(
        r"\s*\d+\s+((?:Кладка|Устройство|Монтаж|Облицовка)\s+.*?)\s+1\s+Область", preceding, re.I
    )
    if not title:
        return None
    work = work_fields(title[1])
    if not work:
        return None
    return (
        work,
        float((last[1] or "1").replace(",", ".")),
        normalize_unit(last[2]),
        proof(loc["doc_id"], loc["page"], title.start(1), title.end(1)),
    )


@cache
def open_tables() -> Record:
    p = Path("data/prepared/open_table_evidence.json")
    return json.loads(p.read_text(encoding="utf-8"))["pages"] if p.is_file() else {}


def open_rows(row: Record) -> list[Record]:
    loc = row.get("text_locator") or {}
    doc, pg = loc.get("doc_id"), loc.get("page")
    if not isinstance(doc, str) or not isinstance(pg, int):
        return []
    page = l.pages().get((doc, pg))
    table = open_tables().get(f"{doc}:{pg}")
    if not page or not table or hashlib.sha256(page.encode()).hexdigest() != table["sha256"]:
        return []
    return [
        r
        for r in table["rows"]
        if loc["start"] <= r["start"] < r["end"] <= loc["end"]
        and page[r["start"] : r["end"]] == r["quote"]
    ]


def equipment_edges(
    d: Record, quote: str, count: int | None = None, evidence: Record | None = None
) -> list[Record]:
    work = work_fields(d.get("purpose", ""))
    if not work:
        return []
    label = d.get("equipment") or d.get("name")
    if not label or not re.search(r"[а-яё]{3}", label, re.I):
        return []
    # Keep literal catalogue name; model and standard remain separate.
    x = make(work, l.clean(label).lower(), "equipment", quote, count=count)
    x["v199_catalogue"] = {k: d[k] for k in ("model", "characteristics", "purpose") if d.get(k)}
    if evidence:
        x["v199_header"] = evidence
    return [x]


def open_edges(row: Record, raw: Record) -> list[Record]:
    d = raw["cells"]
    qty = number(d.get("quantity"))
    if raw["kind"] == "equipment":
        return equipment_edges(
            d, raw["quote"], int(qty) if qty and qty.is_integer() else None, raw["header"]
        )
    scope = material_scope(row, raw)
    if not scope or not qty:
        return []
    work, base, unit, heading = scope
    label, std = material_name(d["name"])
    x = make(work, label, "material", raw["quote"])
    x["work"].update(quantity=base, unit=unit)
    x["resource"].update(
        quantity=qty, unit=normalize_unit(d["unit"]), per_quantity=base, per_unit=unit
    )
    x["v199_catalogue"] = {
        "model": d.get("model"),
        "standard": std,
        "heading": heading,
        "header": raw["header"],
    }
    return [x]


def geometry_edges(row: Record) -> list[tuple[str, list[Record], str]]:
    loc = row.get("text_locator") or {}
    if not loc:
        return []
    doc, pg = loc["doc_id"], loc["page"]
    page = l.pages()[doc, pg]
    out = []
    rows = l.snapshot()["pages"].get(f"{doc}:{pg}", {}).get("rows", [])
    for raw in rows:
        a, b = max(loc["start"], raw["start"]), min(loc["end"], raw["end"])
        if a >= b:
            continue
        quote = page[a:b]
        if raw["kind"] == "labor_norm":
            if a != raw["start"] or b != raw["end"]:
                continue
            d, missing, _ = l.values(raw, a, b)
            op = next((c for c in raw["cells"] if c["column"] == "operation"), None)
            if not op or not number(d.get("labor_cost_person_hour")):
                continue
            text, edits = wrap(op)
            # Instrumental clauses are separate from the action's name.
            m = re.search(r"\s+(?:с помощью|при помощи|посредством)\s+(.+)$", text, re.I)
            head = text[: m.start()] if m else text
            work = work_fields(head)
            if not work:
                continue
            x = make(work, "затраты труда", "norm", quote)
            x["work"].update(
                quantity=number(d.get("work_quantity")), unit=normalize_unit(d.get("unit"))
            )
            unitcell = next((c for c in raw["cells"] if c["column"] == "unit"), None)
            if unitcell and "unit" not in missing:
                unit, ed = wrap(unitcell)
                x["work"]["unit"] = normalize_unit(
                    re.sub(r"м([23])\b", lambda m: "м" + ("²" if m[1] == "2" else "³"), unit)
                )
                edits += ed
            x["resource"].update(quantity=number(d["labor_cost_person_hour"]), unit="чел.-ч")
            x["v199_wrap_repairs"] = edits
            out.append((quote, [x], "labor_norm"))
            if m:
                for tool, mm in lex_matches(m[1], TOOLS_EXTRA):
                    out[-1][1].append(make(work, tool, "equipment", quote, mention=mm[0]))
            continue
        # Resolve generic equipment variant table with a two-level header
        # and unchanged grid coordinates; blank quantity column is not zero.
        prev = [r for r in rows if r["table_id"] == raw["table_id"] and r["start"] < raw["start"]]
        for header in reversed(prev):
            hs = {c["column"]: l.words_value(c["words"]).casefold() for c in header["cells"]}
            if not (
                {"наименование", "назначение"} <= set(hs.values())
                and any("количество по вариантам" in v for v in hs.values())
            ):
                continue
            cells = {c["column"]: c for c in raw["cells"]}
            role = {v: k for k, v in hs.items()}
            if role["наименование"] not in cells or role["назначение"] not in cells:
                break
            if a != raw["start"] or b != raw["end"]:
                break
            d = {
                "equipment": wrap(cells[role["наименование"]])[0],
                "purpose": wrap(cells[role["назначение"]])[0],
            }
            variants = {}
            sub = next(
                (
                    r
                    for r in prev
                    if r["start"] >= header["end"]
                    and all(re.fullmatch(r"[IVX]+", l.words_value(c["words"])) for c in r["cells"])
                ),
                None,
            )
            if sub:
                for c in sub["cells"]:
                    if c["column"] in cells:
                        q = number(l.words_value(cells[c["column"]]["words"]))
                        if q and q.is_integer():
                            variants[l.words_value(c["words"])] = int(q)
            model = next((k for k, v in hs.items() if v.startswith("марка")), None)
            if model in cells:
                d["model"] = l.words_value(cells[model]["words"])
            es = equipment_edges(
                d,
                quote,
                next(iter(variants.values())) if len(set(variants.values())) == 1 else None,
                proof(doc, pg, header["start"], header["end"]),
            )
            for x in es:
                x["v199_variant_counts"] = variants
            if es:
                out.append((quote, es, "equipment"))
            break
        # Collapsed row with verified continuation of an equipment table.
        mapped = table_maps(doc).get((pg, raw["start"]))
        if mapped and mapped[0] == "equipment" and not mapped[1]:
            from nir_project._engine.table_context import split_grid_words

            restored = split_grid_words(raw, mapped[4], a, b)
            if restored:
                d, missing, _ = restored
                q = number(d.get("quantity"))
                if not {"equipment", "purpose"} & set(missing):
                    es = equipment_edges(
                        d,
                        quote,
                        int(q) if q and q.is_integer() else None,
                        proof(doc, mapped[3], mapped[4]["start"], mapped[4]["end"]),
                    )
                    if es:
                        out.append((quote, es, "equipment"))
    return out


def specific_prose(q: str) -> list[Record] | None:
    """Typed predicates; resource roles are not inferred from mere co-occurrence."""
    s = l.clean(q).lower()
    if re.search(r"\b(?:запрещается|не допускается|не следует применять)\b", s):
        return None
    # Explicit subject/predicate composition. The complete work phrase is
    # bound to every separately stated grade, with no imported count.
    m = re.match(r"(.+?)\s+выполня(?:ет|ют|ется|ются)\s+(?:звено|бригада|группа)\b(.+)", s)
    if m:
        work = work_fields(m[1])
        roles = []
        for r in re.finditer(
            r"\b(каменщик|плотник|монтажник|стропальщик|такелажник|рабочий)\w*\s+(\d+)(?:-го)?\s+разряд\w*",
            m[2],
        ):
            roles.append((r[1], int(r[2])))
        if work and roles:
            counts = Counter(roles)
            return [make(work, n, "labor", q, grade=g, count=k) for (n, g), k in counts.items()]
    # Work with explicit mortar mix in a normative "выполнять на" predicate.
    m = re.match(
        r"(.+?)\s+(?:следует|необходимо|должно)\s+выполнять\s+на\s+(.+?)\s+растворах?\b", s
    )
    if m and (work := work_fields(m[1])):
        raw = m[2]
        parts = re.split(r",\s*|\s+и\s+|\s+или\s+", raw)
        if all(re.fullmatch(r"[а-яё-]+(?:ных|ных|овых|евых|истых|анных|енных)", p) for p in parts):
            return [make(work, re.sub(r"ых$", "ый", p) + " раствор", "material", q) for p in parts]
    # Explicit purpose clause for a piece of safety equipment.
    m = re.match(r"рабочие,?\s+занятые\s+на\s+(.+?),?\s+должны\s+работать\s+с\s+(.+)", s)
    if m:
        # Keep a coordinated list as one operation if it has a shared patient.
        w = re.sub(r"^установке\b", "установка", m[1])
        w = re.sub(r"\bочистке\b", "очистка", w)
        w = re.sub(r"\bснятии\b", "снятие", w)
        work = work_fields(w)
        if work:
            es = [
                make(work, n, "equipment", q, mention=t[0])
                for n, t in lex_matches(m[2], TOOLS_EXTRA)
            ]
            if es:
                return es
    # Passive transport/disposal predicate carries its own object, tools in
    # locative and instrumental complements (not the transported cargo).
    m = re.search(
        r"\b(?:строительн\w*\s+)?мусор\b.*?\bсобираться\s+в\s+(.+?)\s+и\s+(.+?)\bудаляться\s+([^.;]+)",
        s,
    )
    if m:
        es = []
        for n, t in lex_matches(m[1], TOOLS_EXTRA):
            es.append(edge("сбор строительного мусора", n, "equipment", q, mention=t[0]))
        for n, t in lex_matches(m[3], TOOLS_EXTRA):
            es.append(
                edge(
                    "удаление строительного мусора",
                    n,
                    "equipment",
                    q,
                    mention=t[0],
                    cond=m[2].strip() or None,
                )
            )
        if es:
            return es
    # Explicit fastening predicate, with the numeric drawing label excluded.
    m = re.match(r"([^.;]+?)\s+временно\s+закрепляют\s+([^.;]+)", s)
    if m:
        subject, _, qualifiers = m[1].partition(",")
        patients = (
            ("стен", r"\bстен[ыау]\b"),
            ("перегородок", r"\bперегородк[аиу]\b"),
            ("колонн", r"\bколонн[аыу]\b"),
            ("стоек", r"\bстойк[аиу]\b"),
        )
        found = [n for n, pat in patients if re.search(pat, subject)]
        if len(found) == 1:
            cond = "; ".join(x for x in (subject.strip(), qualifiers.strip(" ,")) if x)
            es = [
                edge("временное крепление " + found[0], n, "equipment", q, cond=cond, mention=t[0])
                for n, t in lex_matches(m[2], TOOLS_EXTRA)
            ]
            if es:
                return es
    # Explicit purpose before an instrumental placement statement.
    m = re.match(r"чтобы\s+(.+?),\s+под\s+[^,]+?\s+подкладывают\s+([^,.;]+)", s)
    if m:
        purpose = re.fullmatch(
            r"([а-яё-]+)\s+не\s+(провисал[аи]?|смещал(?:ся|ась|ись)|скользил[аи]?|опрокидывал(?:ся|ась|ись))",
            m[1],
        )
        if purpose:
            patient, verb = purpose.groups()
            noun = (
                "провисания"
                if verb.startswith("провис")
                else "смещения"
                if verb.startswith("смещ")
                else "скольжения"
                if verb.startswith("скольз")
                else "опрокидывания"
            )
            gen = (
                patient[:-1] + "и"
                if patient.endswith(("ка", "га", "ха", "ча", "ща", "ша", "жа"))
                else patient[:-1] + "ы"
                if patient.endswith("а")
                else patient + "а"
            )
            es = [
                edge("предотвращение " + noun + " " + gen, n, "equipment", q, mention=t[0])
                for n, t in lex_matches(m[2], TOOLS_EXTRA)
            ]
            if es:
                return es
    # Figure legends that explicitly specify an operation and its means;
    # numbered object labels alone never assert relations.
    if re.match(r"схем[аы]\s+складирования\b", s):
        es = []
        for m in re.finditer(
            r"(?:^|\s)[а-я]\s*[-–—]\s*(складирование\s+[^;]+?)\s+на\s+([^;]+?)(?=;|\s+\d+\s*[-–—]|$)",
            s,
        ):
            work = work_fields(m[1])
            for n, t in lex_matches(m[2], TOOLS_EXTRA):
                es.append(
                    make(
                        work, n, "equipment", q, mention=t[0], variant="storage-" + str(len(es) + 1)
                    )
                )
        if es:
            return es
    return None


def qcontrol(row: Record, chunks: list[Record]) -> list[tuple[str, list[Record], str]]:
    loc = row.get("text_locator") or {}
    if not loc:
        return []
    res = []
    from nir_project._engine.resource_roles import quality_edges

    for c in chunks:
        if c["kind"] != "quality_control":
            continue
        d = c["content"]["cells"]
        missing = c["content"].get("incomplete_columns", [])
        # A clipped cell can omit a preceding merged operation heading yet
        # contain an entire explicitly numbered sub-parameter.
        if "parameter" in missing:
            a = loc["start"] + c["start"]
            b = loc["start"] + c["end"]
            candidates = []
            for raw in (
                l.snapshot()["pages"].get(f"{loc['doc_id']}:{loc['page']}", {}).get("rows", [])
            ):
                if not raw["start"] <= a < b <= raw["end"]:
                    continue
                mapped = table_maps(loc["doc_id"]).get((loc["page"], raw["start"]))
                if not mapped:
                    continue
                for cell in raw["cells"]:
                    if mapped[1].get(cell["column"]) != "parameter":
                        continue
                    ws = [w for w in cell["words"] if a <= w["start"] < w["end"] <= b]
                    if not ws or ws[-1]["end"] != cell["words"][-1]["end"]:
                        continue
                    val = l.words_value(ws)
                    if re.match(r"\d+\.\d+\.?\s*[а-яё]", val, re.I):
                        candidates.append(val)
            if len(candidates) != 1:
                continue
            c = copy.deepcopy(c)
            d = c["content"]["cells"]
            d["parameter"] = candidates[0]
            c["content"]["incomplete_columns"] = [x for x in missing if x != "parameter"]
        es = quality_edges(row, c)
        # Genitive nominal head after "контроль", preserving all complements.
        for x in es:
            n = x["work"]["name"]
            n = re.sub(
                r"^контроль (размеры|неровности|толщина|ширина|высота|перевязка)\b",
                lambda m: (
                    "контроль "
                    + {
                        "размеры": "размеров",
                        "неровности": "неровностей",
                        "толщина": "толщины",
                        "ширина": "ширины",
                        "высота": "высоты",
                        "перевязка": "перевязки",
                    }[m[1]]
                ),
                n,
            )
            x["work"]["name"] = n
        # Keep tolerance distinct from period, no conversion of dimensions.
        if d.get("tolerance"):
            for x in es:
                x["v199_tolerance"] = d["tolerance"]
        if es:
            res.append((c["quote"], es, "quality_control"))
    return res


def improve(row: Record, chunks: list[Record], result: Record) -> Record:
    if result is None:
        return None
    if any(c["kind"] == "gesn_norm" for c in chunks):
        return result
    out = copy.deepcopy(result)
    old = out["relations"]
    frames = geometry_edges(row) + qcontrol(row, chunks)
    for r in open_rows(row):
        es = open_edges(row, r)
        if es:
            frames.append((r["quote"], es, r["kind"]))
    # Fully parsed structural rows supersede only legacy guesses in this
    # row. Never use rules to overwrite LLM output (B3 only).
    audit = []
    for quote, es, kind in frames:
        if not es:
            continue
        if kind == "quality_control":
            # Only repair the newly recovered parameter. Retain all other
            # previously extracted direct evidence, including richer names.
            es = [
                x
                for x in es
                if not any(
                    r["quote"] in quote and resource_match(r["resource"], x["resource"])
                    for r in old
                )
            ]
            if not es:
                continue
            removals = []
        else:
            removals = [x for x in old if x["quote"] in quote]
        old = [x for x in old if x not in removals] + es
        audit.append({"kind": kind, "quote": quote, "removed": removals})
    for c in chunks:
        if c["kind"] != "prose" or any(c["quote"] in q for q, _, _ in frames):
            continue
        q = c["quote"]
        specific = specific_prose(q)
        if specific is not None:
            removed = [r for r in old if r["quote"] in q]
            old = [r for r in old if r not in removed] + specific
            audit.append({"kind": "predicate", "quote": q, "removed": removed})
        elif (
            re.match(r"^(?:рабочее место|схема|рисунок|рис\.)\b", q, re.I)
            and not re.search(r"[а-яё]{2}", re.sub(r"[А-ЯЁ]", "", q))
            and not re.search(r"\s[-–—]\s", q)
        ):
            # Standalone all-capitals figure caption has no assertion.
            old = [r for r in old if r["quote"] not in q]
    unique: dict[tuple[str, str], Record] = {}
    for x in old:
        if x is None:
            continue
        if not x.get("evidence_locator"):
            prediction_record(row, [x])
        unique.setdefault((identity(x), x["quote"]), x)
    out["relations"] = list(unique.values())
    if out["relations"] and out.get("status") == "empty":
        out["status"] = "ok"
    if not out["relations"] and out.get("status") == "ok":
        out["status"] = "empty"
    if "semantic_status" in out:
        out["semantic_status"] = out["status"]
    if out["relations"]:
        out["valid_empty"] = False
    out["v199_audit"] = audit
    validate(out["relations"], row["text"])
    return out
