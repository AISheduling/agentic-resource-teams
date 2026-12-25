"""Classical lexical baseline. Conservative rules; no model or gold access."""

import argparse
import re
import time
from pathlib import Path

from nir_project.data_io import Record, method_input, prediction_record, read_jsonl, write_jsonl
from nir_project.extraction.normalization import load_dictionary, normalize_unit, parse_number
from nir_project.extraction.schema import validate


def extract_legacy(row: Record) -> list[Record]:
    row = method_input(row)
    text = row["text"]
    context = row.get("context") or ""
    if re.search(r"Наименование (?:видов )?работ", text, re.I):
        return []
    work = None
    for s in (text, context):
        m = re.search(r"кладк[ауи]\s+[^.;:\n]+?(?:стен|перегородок)", s, re.I)
        if m:
            work = re.sub(r"^кладк[ауи]", "кладка", m.group().lower())
            break
    if not work:
        m = re.search(r"возведению\s+(внутренних стен из кирпича)", text, re.I)
        if m:
            work = "кладка внутренних кирпичных стен"
    if not work:
        return []
    attrs: Record = {}
    m = re.search(r"толщиной\s+(\d+(?:,\d+)?)\s*(мм|см)", context + " " + text, re.I)
    if m:
        attrs["thickness_mm"] = parse_number(m[1]) * (10 if m[2] == "см" else 1)
    base = re.search(r"(?:на|измеритель)\s*(\d+)?\s*(м[23²³])", text, re.I)
    if not base:
        base = re.search(r"измеритель\s*(\d+)?\s*(м[23²³])", context, re.I)
    q = float(base[1] or 1) if base else None
    u = normalize_unit(base[2]) if base else None
    result: list[Record] = []

    def add(
        name: str,
        typ: str,
        quote: str,
        grade: int | str | None = None,
        count: int | None = None,
        quantity: float | None = None,
        unit: str | None = None,
        rate: bool = False,
    ) -> None:
        relation = {
            "labor": "requires_labor",
            "equipment": "requires_equipment",
            "material": "requires_material",
            "norm": "has_labor_norm",
        }[typ]
        result.append(
            dict(
                work=dict(name=work, quantity=q, unit=u, attributes=attrs.copy()),
                relation=relation,
                resource=dict(
                    name=name,
                    type=typ,
                    grade=grade,
                    count=count,
                    quantity=quantity,
                    unit=unit,
                    per_quantity=q if rate else None,
                    per_unit=u if rate else None,
                ),
                quote=quote,
                conditions=None,
                variant_id=None,
            )
        )

    if re.search(r"исполнител|состав|звено|бригада|разряда\s*[-—–]\s*\d", text, re.I):
        groups: dict[tuple[str, int | str], list[re.Match[str]]] = {}
        for m in re.finditer(
            r"(каменщик|плотник|монтажник-такелажник|стропальщик)\s+(\d+(?:\s*[-–]\s*\d+)?)\s*разряда\s*(?:\([^)]*\)\s*)?(?:[-—–]\s*(\d+))?",
            text,
            re.I,
        ):
            raw_grade = re.sub(r"\s+", "", m[2])
            g: int | str = int(raw_grade) if raw_grade.isdigit() else raw_grade
            groups.setdefault((m[1].lower(), g), []).append(m)
        for (name, g), ms in groups.items():
            add(
                name,
                "labor",
                text[ms[0].start() : ms[-1].end()],
                g,
                sum(int(m[3]) for m in ms) if all(m[3] for m in ms) else None,
            )
    # Bind equipment to a local clause, never to the entire page.
    # If the clause explicitly concerns another operation, abstain.
    resource_patterns = {}
    for dictionary in ("masonry", "construction"):
        resource_patterns.update(load_dictionary(dictionary)["resources"]["equipment"])
    for clause_match in re.finditer(r"[^;.!?]+(?:[.!?](?=\s|$)|$|;)", text):
        clause = clause_match[0].strip()
        if not re.search(
            r"использу|применя|установить|подготовить|доставля|подач|подают|осуществля",
            clause,
            re.I,
        ) or re.search(r"это временные устройства|перемыч|подач[аеу] блоков", clause, re.I):
            continue
        seen: set[int] = set()
        for name, aliases in resource_patterns.items():
            m = re.search(
                r"(?<!\w)(?:" + "|".join(map(re.escape, [name, *aliases])) + r")(?!\w)",
                clause,
                re.I,
            )
            if m and not any(i in seen for i in range(m.start(), m.end())):
                add(name, "equipment", clause)
                seen.update(range(m.start(), m.end()))
    if re.search(r"расход материалов", text, re.I):
        for m in re.finditer(
            r"\d\s+([А-Яа-я][^\n]*?)\s+(шт\.|м3|кг)\s+(\d+(?:,\d+)?)(?=\s+\d\s|$)", text
        ):
            name = re.split(r"ГОСТ|По проекту|—", m[1])[0].strip().lower()
            add(
                name,
                "material",
                m.group(),
                quantity=parse_number(m[3]),
                unit=normalize_unit(m[2]),
                rate=True,
            )
    m = re.search(
        r"Затраты труда(?:\s+в)?\s+(?:на\s+\d+\s*м[23]\s+)?чел\.-ч\.?\s*"
        r"(?:на\s+\d+\s*м[23]\s+)?(\d+(?:,\d+)?)",
        text,
        re.I,
    )
    if m:
        add(
            "затраты труда",
            "norm",
            m.group(),
            quantity=parse_number(m[1]),
            unit="чел.-ч",
            rate=True,
        )
    return validate(result, text)


# Domain lexicon: explicit mentions only. Long forms take precedence over short forms.
# No fragment IDs, gold labels, or model predictions are consulted.
EQUIPMENT = (
    ("башенный кран", r"башенн\w*\s+кран\w*"),
    ("монтажный кран", r"монтажн\w*\s+кран\w*"),
    ("грузоподъемный кран", r"грузопод[ъь][её]мн\w*\s+кран\w*"),
    ("кран", r"кран\w*"),
    ("инвентарные подмости", r"инвентарн\w*\s+подмост\w*"),
    (
        "подмости шарнирно-панельные",
        r"(?:шарнирно[- ]панельн\w*\s+подмост\w*|подмост\w*\s+шарнирно[- ]панельн\w*)",
    ),
    ("подмости для кирпичной кладки", r"подмост\w*\s+для кирпичной кладки"),
    ("подмости", r"подмост\w*"),
    ("леса", r"лес(?:а|ов|ах|ами)"),
    ("средства подмащивания", r"средств\w*\s+подмащивания"),
    ("ограждение подмостей", r"ограждени\w*\s+подмост\w*"),
    (
        "ящик для раствора",
        r"ящик\w*\s+(?:для|с)\s+раствор\w*|(?:перегрузк\w*|подач\w*).{0,55}в ящик\w*",
    ),
    ("поддон с металлическими крючьями", r"поддон\w*\s+с металлическими крючьями"),
    ("поддон", r"поддон\w*"),
    ("контейнер", r"контейнер\w*"),
    ("кельма", r"кельм\w*"),
    ("растворная лопата", r"растворн\w*\s+лопат\w*"),
    ("лопата", r"лопат\w*"),
    ("расшивка", r"расшивк\w*(?=\s+для\s+выпуклых)"),
    ("молоток-кирочка", r"молот\w*[- ]кирочк\w*"),
    ("швабровка", r"швабровк\w*"),
    ("уровень гибкий водяной", r"уровень\s+гибкий\s+водяной"),
    ("уровень", r"уров(?:ень|нем|ня|ню|ни)"),
    ("правило контрольное", r"правило контрольное"),
    ("правило", r"правил(?:о|ом)"),
    ("деревянный угольник", r"деревянн\w*\s+угольник\w*"),
    ("угольник", r"угольник\w*"),
    ("отвес", r"отвес\w*"),
    ("нивелир", r"нивелир\w*"),
    ("линейка", r"линейк\w*"),
    ("рулетка", r"рулетк\w*"),
    ("шнур-причалка", r"шнур\w*[- ]причалк\w*"),
    ("причальный шнур", r"причальн\w*\s+шнур\w*"),
    ("шнур разметочный", r"шнур разметочный"),
    ("рейка-порядовка", r"рейк\w*\s*[-–]\s*порядовк\w*"),
    ("порядовка", r"порядов\w*"),
    ("причальная скоба", r"причальн\w*\s+скоб\w*"),
    ("струбцина", r"струбцин\w*"),
    ("передвижной хомут", r"передвижн\w*\s+хомут\w*"),
    ("дощатая опалубка", r"дощат\w*\s+опалубк\w*"),
    ("поддерживающая стойка", r"поддерживающ\w*(?:\s+ее)?\s+стойк\w*"),
    ("авторастворовоз", r"авторастворовоз\w*"),
    ("установка типа СО-126", r"установк\w*\s+типа\s+СО-126"),
    ("машина для подачи раствора СО-126", r"машин\w*\s+для подачи раствора СО-126"),
    ("компрессор КС-9", r"компрессор\w*\s+КС-9"),
    ("футляр траверсный", r"футляр\w*\s+траверсн\w*"),
    ("траверсный футляр", r"траверсн\w*\s+футляр\w*"),
    ("строп 4-ветвевой", r"строп\w*\s+4-ветвев\w*"),
    ("шнековый агрегат", r"шнеков\w*\s+агрегат\w*"),
    ("ограждающий захват", r"ограждающ\w*\s+захват\w*"),
    ("грузозахватное устройство", r"грузозахватн\w*\s+устройств\w*"),
    ("раздаточный бункер", r"раздаточн\w*\s+бункер\w*"),
    ("автосамосвал", r"автосамосвал\w*"),
    ("поворотная бадья", r"поворотн\w*\s+бадь\w*"),
    ("ветошь", r"ветош\w*"),
    ("каска строительная", r"каск\w*\s+строительн\w*"),
    ("рукавицы рабочие", r"рукавиц\w*\s+рабочи\w*"),
    ("пояс предохранительный", r"пояс\w*\s+предохранительн\w*"),
    ("ведро", r"вед(?:ро|ра|ром)"),
    ("молоток стальной строительный", r"молоток стальной строительный"),
)

MATERIALS = (
    (
        "кирпич керамический одинарный полнотелый",
        r"кирпич\w*\s+керамическ\w*\s+одинарн\w*\s+полнотел\w*",
    ),
    ("кирпич керамический лицевой", r"кирпич\w*\s+керамическ\w*\s+лицев\w*"),
    ("лицевой кирпич", r"лицев\w*\s+кирпич\w*"),
    ("облицовочный кирпич", r"облицовочн\w*\s+кирпич\w*"),
    ("керамический кирпич", r"керамическ\w*\s+кирпич\w*"),
    ("строительный кирпич", r"строительн\w*\s+кирпич\w*"),
    ("маячный кирпич", r"маячн\w*\s+кирпич\w*"),
    ("кирпич", r"кирпич(?:а|ей|ом|и|у|ами|ах|е)?"),
    ("пустотелый керамический камень", r"пустотел\w*\s+керамическ\w*\s+кам[ен][н]?\w*"),
    ("керамический камень", r"керамическ\w*\s+кам(?:ен|н)\w*"),
    ("стеновой камень Сплитер", r"стенов\w*\s+кам(?:ен|н)\w*\s*[\"«]?сплитер[\"»]?"),
    ("камень Сплитер", r"кам(?:ен|н)\w*\s*[\"«]?сплитер[\"»]?"),
    ("камень", r"кам(?:ень|ня|ни|нем|ней|нями|ню)"),
    ("раствор цементный", r"(?:раствор\w*\s+цементн\w*|цементн\w*\s+раствор\w*)"),
    ("кладочный раствор", r"раствор\w*|растворн\w*\s+постел\w*"),
    ("арматурная сетка", r"(?:арматурн\w*\s+сетк\w*|сетк\w*\s+арматурн\w*)"),
    ("металлическая сетка", r"металлическ\w*\s+сетк\w*"),
    ("арматурный стержень", r"арматурн\w*\s+стержн\w*"),
    ("стальной уголок", r"стальн\w*\s+уголк\w*"),
    ("болт", r"болт\w*"),
    ("сборная железобетонная перемычка", r"сборн\w*\s+железобетонн\w*\s+перемыч\w*"),
    ("блок газобетонный", r"газобетонн\w*\s+блок\w*|блок\w*\s+газобетонн\w*"),
    ("брусковая железобетонная перемычка", r"брусков\w*\s+железобетонн\w*\s+перемыч\w*"),
    ("термопакет оконных перемычек", r"термопакет\w*\s+оконных перемычек"),
)

LABOR = (
    ("каменщик", r"каменщик\w*"),
    ("плотник", r"плотник\w*"),
    ("монтажник-такелажник", r"монтажник\w*[-–]такелажник\w*"),
    ("стропальщик", r"стропальщик\w*"),
    ("машинист", r"машинист\w*"),
    ("мастер", r"мастер\w*"),
    ("прораб", r"прораб\w*"),
    ("бригадир", r"бригадир\w*"),
)


def lex_matches(
    text: str, patterns: tuple[tuple[str, str], ...]
) -> list[tuple[str, re.Match[str]]]:
    occupied: list[tuple[int, int]] = []
    matches = []
    for name, pattern in patterns:
        for match in re.finditer(r"(?<!\w)(?:" + pattern + r")(?!\w)", text, re.I):
            if any(match.start() < end and start < match.end() for start, end in occupied):
                continue
            occupied.append(match.span())
            matches.append((name, match))
    return matches


def work_context(context: str, text: str) -> tuple[str | None, Record]:
    heading = context.split("\n", 1)[0].lower()
    source = heading or text.lower()
    name = None
    if re.search(r"кладк[аиуе].{0,55}глухих перегородок", source):
        name = "кладка глухих перегородок"
    elif re.search(r"кладк[аиуе].{0,55}простых внутренних кирпичных стен", source):
        name = "кладка простых внутренних кирпичных стен"
    elif re.search(r"кладк[аиуе].{0,55}сложных наружных кирпичных стен", source):
        name = "кладка сложных наружных кирпичных стен"
    elif re.search(r"кладк[аиуе].{0,55}сложных наружных стен", source):
        name = "кладка сложных наружных стен"
    elif re.search(
        r"(?:кладк[аиуе].{0,45}внутренних стен|"
        r"кладк[аиуе].{0,25}внутренних кирпичных стен|"
        r"возведен\w+ внутренних стен из кирпича)",
        source,
    ):
        name = (
            "кладка внутренних кирпичных стен" if "кирпич" in source else "кладка внутренних стен"
        )
    elif re.search(r"кладк[аиуе].{0,30}наружн\w* стен", source):
        name = "кладка наружных кирпичных стен" if "кирпич" in source else "кладка наружных стен"
    elif re.search(r"кладк[аиуе]\s+стен", source):
        name = "кладка стен"
    elif re.search(r"кладк[аиуе]\s+перегородок", source):
        name = "кладка перегородок"
    attrs: Record = {}
    m = re.search(r"толщиной\s+(\d+(?:,\d+)?)\s*(мм|см)", heading or text, re.I)
    if m:
        attrs["thickness_mm"] = parse_number(m[1]) * (10 if m[2] == "см" else 1)
    if "армирован" in (heading or text.lower()):
        attrs["reinforced"] = True
    if "с проемами" in heading:
        attrs["openings"] = True
    if "под штукатурку" in heading:
        attrs["finish"] = "под штукатурку"
    elif "односторонней расшивкой" in heading.replace("\xad ", ""):
        attrs["finish"] = "односторонняя расшивка швов"
    elif "расшивкой швов" in heading:
        attrs["finish"] = "расшивка швов"
    return name, attrs


def operation(phrase: str) -> str | None:
    # Operations with their own resources must not inherit the masonry work name.
    s = phrase.casefold()
    if re.search(
        r"укладк\w*\s+сборных железобетонных перемычек|"
        r"сборные железобетонные перемычки.+устанавлива",
        s,
    ):
        return "монтаж сборных железобетонных перемычек оконных и дверных проемов"
    if re.search(r"подач\w*.+газобетонн\w* блок\w*", s):
        return "подача газобетонных блоков"
    if re.search(r"подач\w*.+раствор", s) and "кран" in s:
        return "подача кладочного раствора"
    if "временн" in s and "усилива" in s and "столб" in s:
        return "временное усиление кирпичных столбов"
    if re.search(r"армирование кирпичных столбов", s):
        return "армирование кирпичных столбов"
    if re.search(r"армирование кладки", s):
        return "армирование кладки"
    if re.search(r"кладк\w* забутки", s):
        return "кладка забутки"
    if re.search(r"контрол\w* правильност\w* установк|правильность установки", s):
        return "контроль правильности установки"
    return None


ACTIVE = re.compile(
    r"исполнител|разряд|каменщик|применя|использу|подач|подают|установ|"
    r"уклад|выклад|расклад|разравнив|расстил|подрез|прижим|зажим|"
    r"осажив|заполня|проверя|проверить|контрол|натягива|закрепля|"
    r"расшивк|утепля|подогрева|перегруз|стягива|усилива|возвод|"
    r"размещен|перемещен|снятие|перечень|потребность|расход|инструменты для|"
    r"количество|кол\.|ед\. изм|марка раствора|арматурн\w*\s+сетк",
    re.I,
)
NEGATIVE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?(?:не допускается|запрещается|"
    r"стандартный .*кирпич|подмости\s*[-—–]\s*это|"
    r"карты трудовых процессов являются|настоящая технологическая карта разработана|"
    r"рисунок\s+\d+\s*[-–]\s*кладка|до набора раствором)",
    re.I,
)


def extract(row: Record) -> list[Record]:
    source = method_input(row)
    text: str = source["text"]
    context: str = source.get("context") or ""
    if NEGATIVE.search(text) or re.search(
        r"\.{8,}|^\d+(?:\.\d+)*\s+технологическая карта разработана", text, re.I
    ):
        return []
    # Header-only table fragments contain no data.
    if re.search(
        r"график трудового процесса|калькуляция трудовых затрат|таблица \d+\s*[-–]\s*показатели",
        text,
        re.I,
    ) and not re.search(r"каменщик\s+К|\d+[,\.]\d+", text, re.I):
        return []
    default, attrs = work_context(context, text)
    sections = re.search(r"типов\w+ этаж\w* секци\w*\s*№\s*(\d+(?:\s*,\s*\d+)*)", context, re.I)
    if sections:
        numbers = ", ".join(re.findall(r"\d+", sections[1]))
        default, attrs = f"возведение типового этажа секций {numbers}", {}
    result: list[Record] = []
    seen: set[tuple[str, str, str, int | str | None]] = set()

    def add(
        name: str,
        typ: str,
        quote: str,
        w: str,
        a: Record,
        grade: int | str | None = None,
        count: int | None = None,
        quantity: float | None = None,
        unit: str | None = None,
        per_quantity: float | None = None,
        per_unit: str | None = None,
        condition: str | None = None,
    ) -> None:
        key = (w, typ, name, grade)
        if key in seen or quote not in text:
            return
        seen.add(key)
        result.append(
            dict(
                work=dict(name=w, quantity=per_quantity, unit=per_unit, attributes=a.copy()),
                relation={
                    "labor": "requires_labor",
                    "equipment": "requires_equipment",
                    "material": "requires_material",
                    "norm": "has_labor_norm",
                }[typ],
                resource=dict(
                    name=name,
                    type=typ,
                    grade=grade,
                    count=count,
                    quantity=quantity,
                    unit=unit,
                    per_quantity=per_quantity,
                    per_unit=per_unit,
                ),
                quote=quote,
                conditions=condition,
                variant_id=None,
            )
        )

    # Keep the qualified staffing and quantitative formulas from B3-v1.
    # The canonical scope comes from the source heading rather than the gold annotation.
    legacy = extract_legacy(row)
    for rel in legacy:
        if rel["relation"] not in ("requires_labor", "has_labor_norm", "requires_material"):
            continue
        v = rel["resource"]
        add(
            v["name"],
            v["type"],
            rel["quote"],
            default or rel["work"]["name"],
            attrs,
            v["grade"],
            v["count"],
            v["quantity"],
            v["unit"],
            v["per_quantity"],
            v["per_unit"],
        )

    # Split numbered operation/table rows and then sentences; retain original evidence.
    is_table = bool(
        re.search(r"график трудового процесса|потребность в |наименование.*кол", context, re.I)
        or re.search(r"ед\. изм|Количество\s+1\s|\bшт\.?\s+\d+\s+\d+\s+[А-ЯЁ]", text, re.I)
    )
    pieces = (
        re.split(r"(?=\s\d{1,2}\s+(?:§|[А-ЯЁ][а-яё]))", text) if is_table or not default else [text]
    )
    for piece in pieces:
        if not piece.strip():
            continue
        clauses = (
            [piece.strip()]
            if is_table
            else re.split(r"(?<=[.!?;])\s+(?=[А-ЯЁа-яё-])", piece.strip())
        )
        for clause in clauses:
            if not clause or NEGATIVE.search(clause):
                continue
            s = clause.replace("\xad ", "").replace("\xad", "")
            # Specific table operation or masonry context.
            op = operation(s)
            w = op or default
            if not w and re.search(r"кладк|каменн|каменщик|раствор", s, re.I):
                w = "каменная кладка"
            if not w:
                continue
            a = attrs if w == default else {}
            if not (is_table or ACTIVE.search(s)):
                continue
            if re.search(r"для монтажа перемычек", s, re.I) and not op:
                continue
            if re.search(
                r"это временные устройства|направление движения|"
                r"схема размещения нагрузок|рисунок \d+\s*-\s*кладка",
                s,
                re.I,
            ):
                continue
            if re.search(
                r"требования безопасности|несчастные случаи|меры предосторожности", s, re.I
            ):
                continue
            equipment = lex_matches(s, EQUIPMENT)
            material = lex_matches(s, MATERIALS)
            labor = lex_matches(s, LABOR)
            # Cargo is not a resource consumed by the handling task.
            handling = w.startswith("подача") or w.startswith("перегрузка")
            for name, m in equipment:
                # A level of a structure is not a measuring level.
                if name == "уровень" and not re.search(
                    r"уровнем|по уровню|уровень строительный|правилом и уровнем", s, re.I
                ):
                    continue
                count = None
                if is_table:
                    qty = re.search(r"\bшт\.?\s+(\d+)(?![\d,.])", s[m.end() :], re.I)
                    if qty and int(qty[1]) > 0:
                        count = int(qty[1])
                add(name, "equipment", clause, w, a, count=count)
            for name, m in material:
                if handling:
                    continue
                # Do not count material words in names of equipment alone.
                if any(m.start() >= e.start() and m.end() <= e.end() for _, e in equipment):
                    continue
                # References to a profession or abstract standard are not resource-use claims.
                if re.search(r"ГОСТ", s, re.I) and not (is_table or ACTIVE.search(s)):
                    continue
                quantity = None
                unit = None
                if is_table:
                    qty = re.search(
                        r"\b(1000 шт\.?|шт\.?|м[23²³]|кг|т)\s+(\d+(?:[,.]\d+)?)", s[m.end() :], re.I
                    )
                    if qty and parse_number(qty[2]) > 0:
                        quantity, unit = parse_number(qty[2]), normalize_unit(qty[1])
                add(name, "material", clause, w, a, quantity=quantity, unit=unit)
            # Labor mentions must be actual actors, not a destination (e.g. "место каменщиков").
            for name, m in labor:
                if handling or re.search(r"рабоч(?:ее|ие|их) мест\w*\s+каменщиков", s, re.I):
                    continue
                if (
                    re.search(r"каменщик\s*К", s, re.I)
                    or re.search(r"каменщик\s+\d", s, re.I)
                    or re.search(r"каменщик\s+\w+ет\b", s, re.I)
                ):
                    grade = re.match(r"\s+(\d+(?:\s*[-–]\s*\d+)?)\s*разряд", s[m.end() :], re.I)
                    g: int | str | None = None
                    if grade:
                        raw = re.sub(r"\s+", "", grade[1])
                        g = int(raw) if raw.isdigit() else raw
                    if g is None and any(
                        k[0] == w and k[1] == "labor" and k[2] == name for k in seen
                    ):
                        continue
                    add(name, "labor", clause, w, a, grade=g, count=1 if g is not None else None)
            # Numbered labor chart rows: last numeric cell is explicitly headed labor minutes.
            if re.search(r"затраты труда.*чел\.?[- ]?мин", context, re.I) and re.search(
                r"каменщик\s+К", s, re.I
            ):
                nums = re.search(r"(\d+(?:[,.]\d+)?)\s*$", s)
                if nums and parse_number(nums[1]) > 0:
                    add(
                        "затраты труда",
                        "norm",
                        clause,
                        w,
                        a,
                        quantity=parse_number(nums[1]),
                        unit="чел.-мин",
                    )
    return validate(result, text)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--legacy", action="store_true", help="Original B3 rules")
    a = p.parse_args()
    results = []
    for row in read_jsonl(a.input):
        started = time.perf_counter()
        try:
            result = prediction_record(row, extract_legacy(row) if a.legacy else extract(row))
        except (ValueError, KeyError, TypeError) as exc:
            result = dict(fragment_id=row["fragment_id"], relations=[], error=str(exc))
        result.update(
            configuration="B3",
            rule_version="v1" if a.legacy else "v2",
            elapsed_seconds=time.perf_counter() - started,
            input_tokens=0,
            output_tokens=0,
        )
        results.append(result)
    write_jsonl(a.output, results)


if __name__ == "__main__":
    main()
