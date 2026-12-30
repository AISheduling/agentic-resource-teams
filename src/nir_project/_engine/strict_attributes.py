"""Typed source-only evidence policy for every extraction stage."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from nir_project.core.grounding import match_words as match_words
from nir_project.core.grounding import nums
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.data_io import Record

NUMBER = r"\d+(?:[.,]\s*\d+)?"
UNIT = (
    "(?:тыс\\.?\\s*шт\\.?|куб\\.?\\s*м\\.?|кв\\.?\\s*м\\.?|чел\\.?\\s*[-– "
    "]?\\s*(?:ч|мин)\\.?|маш\\.?\\s*[-– ]?\\s*ч\\.?|м[²³23]|мм|см|м\\.?|кг|т|л|шт\\.?|компл"
    "\\.?|про[её]м\\w*|чел\\.?|ч\\.?|мин\\.?|пог\\.?\\s*м\\.?)"
)
UNKNOWN = re.compile(r"не (?:указан|подтвержден|определен)|по проекту|^[-—–]+$", re.I)
NUMWORDS = {
    "один": 1,
    "одна": 1,
    "одно": 1,
    "одного": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трех": 3,
    "трёх": 3,
    "четыре": 4,
    "четырех": 4,
    "четырёх": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
}
MEASURE = re.compile(r"(?<![\d.,])(" + NUMBER + r")\s*(" + UNIT + r")(?=\s|[,.;:)\]]|$)", re.I)
NUMTOKEN = r"(?:[1-9]\d*|" + "|".join(NUMWORDS) + r")"


def number(s: str) -> float:
    return float(re.sub(r"\s+", "", s).replace(",", "."))


def unique[T](values: Sequence[T]) -> T | None:
    seq = list(dict.fromkeys(values))
    return seq[0] if len(seq) == 1 else None


def unit_form(s: str) -> str | None:
    s = s.strip()
    normalized = normalize_unit(s)
    if normalized != s:
        return normalized
    m = re.fullmatch(r"(\d+)\s*(" + UNIT + r")", s, re.I)
    if m:
        return normalize_unit(m[1] + " " + m[2])
    return normalize_unit(s)


def cell_measure(value: str, unit: str) -> tuple[float, str | None] | None:
    if (
        not isinstance(value, str)
        or not isinstance(unit, str)
        or UNKNOWN.search(value)
        or UNKNOWN.search(unit)
    ):
        return None
    if not re.fullmatch(NUMBER, value.strip()) or not re.fullmatch(
        r"(?:[1-9]\d*\s*)?" + UNIT, unit.strip(), re.I
    ):
        return None
    q = number(value)
    return (q, unit_form(unit)) if q > 0 and math.isfinite(q) else None


def typed_measure(text: str) -> tuple[float, str | None] | None:
    m = re.fullmatch(r"\s*(" + NUMBER + r")\s*(" + UNIT + r")\s*", text, re.I)
    return cell_measure(m[1], m[2]) if m else None


def clauses(q: str) -> list[str]:
    return [s.strip() for s in re.split(r";|\n|(?<=[.!?])\s+(?=[А-ЯЁ])", q) if s.strip()]


def local_clauses(q: str, name: str) -> list[str]:
    return [s for s in clauses(q) if match_words(name, s)]


def cells_from(chunk: Record) -> dict[Any, str]:
    c = chunk.get("content")
    if not isinstance(c, dict):
        return {}
    missing = set(c.get("incomplete_columns", []))
    return {
        k: str(val)
        for k, val in c.get("cells", {}).items()
        if k not in missing and val is not None and not UNKNOWN.search(str(val))
    }


def header_unit(text: str, work: str) -> str | None:
    """Only explicitly labelled units, never inferred from nearby resource qty."""
    hits = []
    for clause in clauses(text):
        if not match_words(work, clause) and not re.search(
            r"объ[её]м\s+работ|единиц\w*\s+измерения\s+работ", clause, re.I
        ):
            continue
        for m in re.finditer(
            r"(?:объ[её]м\s+работ|единиц\w*\s+измерения\s+работ|объ[её]м\s+[^:;,()]{2,65})\s*[,:(]\s*("
            + UNIT
            + r")(?=\s|[),.;]|$)",
            clause,
            re.I,
        ):
            hits.append(unit_form(m[1]))
    return unique(hits)


def local_values(x: Record, chunk: Record) -> Record:
    q = chunk["quote"]
    content = chunk.get("content", q)
    table = isinstance(content, dict)
    cells = cells_from(chunk)
    kind = chunk.get("kind", "prose")
    name = x["name"]
    work = x["work"]
    typ = x["type"]
    out: Record = {}
    # Heading is only a document-provided scope, not a guessed neighbour's value.
    heading = chunk.get("work_context") or ""
    header = header_unit(heading, work) if heading else None
    from nir_project._engine.context_graph import header_units

    if not header:
        header = header_units(chunk.get("table_header_context", []), work)
    if isinstance(content, dict):
        work_unit = cells.get("work_unit") or (
            cells.get("unit")
            if kind in ("work_volume", "labor_norm")
            or (cells.get("work_quantity") and re.search(r"объ[её]м работ", q, re.I))
            else None
        )
        if (
            not work_unit
            and "unit" not in content.get("incomplete_columns", [])
            and kind in ("work_volume", "labor_norm")
        ):
            work_unit = header
        if cells.get("work_quantity") and work_unit:
            value = cell_measure(cells["work_quantity"], work_unit)
            if value:
                out["work_quantity"], out["work_unit"] = value
        if (
            kind in ("work_volume", "labor_norm")
            and "work_quantity" not in out
            and cells.get("work_quantity")
            and re.fullmatch(NUMBER, cells["work_quantity"].strip())
            and number(cells["work_quantity"]) > 0
        ):
            out["work_quantity"] = number(cells["work_quantity"])
        if (
            "work_unit" not in out
            and work_unit
            and re.fullmatch(r"(?:[1-9]\d*\s*)?" + UNIT, work_unit.strip(), re.I)
            and kind in ("work_volume", "labor_norm")
        ):
            out["work_unit"] = unit_form(work_unit)
        if (
            typ in ("material", "equipment")
            and typ in cells
            and match_words(name, cells[typ] + " " + cells.get("brand", cells.get("model", "")))
            and "quantity" in cells
        ):
            value = cell_measure(cells["quantity"], cells.get("unit", ""))
            # Dedicated equipment count column: integer quantity, no explicit unit required,
            # except when unit was clipped or the row is explicitly unknown.
            if (
                value is None
                and typ == "equipment"
                and kind == "equipment"
                and "unit" not in content.get("cells", {})
                and "unit" not in content.get("incomplete_columns", [])
                and re.fullmatch(r"[1-9]\d*", cells["quantity"].strip())
            ):
                out["count"] = int(cells["quantity"])
            elif value:
                measure_n, u = value
                if typ == "equipment" and u == "шт." and measure_n.is_integer():
                    out["count"] = int(measure_n)
                else:
                    out.update(quantity=measure_n, unit=u)
            elif (
                value is None
                and typ in ("material", "equipment")
                and re.fullmatch(NUMBER, cells["quantity"].strip())
                and number(cells["quantity"]) > 0
            ):
                # Known number, unknown measurement unit. No assumption about count.
                out["quantity"] = number(cells["quantity"])
        if typ == "norm":
            col = next(
                (k for k in ("labor_cost_person_min", "labor_cost_person_hour") if k in cells), None
            )
            if col:
                values = [n for n in nums(cells[col]) if n > 0]
                wanted = x.get("quantity")
                try:
                    wanted = float(str(wanted).replace(",", "."))
                except (ValueError, TypeError):
                    wanted = None
                n = values[0] if len(values) == 1 else wanted if wanted in values else None
                if len(values) > 1 and n is None:
                    raise ValueError("ambiguous labor norm: select actual column value")
                if n is not None:
                    out.update(quantity=n, unit="чел.-мин" if col.endswith("_min") else "чел.-ч")
        if typ == "material" and "quantity" in out:
            caption = re.search(
                "(?:потребность в материалах|расход материалов|норм[аы] расхода "
                "материалов)\\s+на\\s+(" + NUMBER + r")\s*(" + UNIT + r")\s+([^:;.]+)",
                heading,
                re.I,
            )
            if caption and match_words(work, caption[3]):
                out.update(per_quantity=number(caption[1]), per_unit=unit_form(caption[2]))
            elif kind == "materials_per_m3":
                out.update(per_quantity=1, per_unit="м³")
        if typ == "norm" and kind == "labor_graph" and "quantity" in out:
            caption = re.search(
                r"график трудового процесса\s+на\s+(" + NUMBER + r")\s*(" + UNIT + r")\s+кладк\w*",
                heading,
                re.I,
            )
            if caption and number(caption[1]) > 0:
                out.update(per_quantity=number(caption[1]), per_unit=unit_form(caption[2]))
        if typ == "labor":
            q = cells.get("performers", "") + "; " + cells.get("operation", "")
        elif cells.get("operation"):
            q = cells["operation"]
    if typ == "labor":
        token = r"[а-яё-]+(?:\s+[а-яё-]+){0," + str(max(0, len(name.split()) - 1)) + r"}"
        grades = []
        counts = []
        roles = set()
        for clause in local_clauses(re.sub(r"(?<=[0-9]);\s*(?=[КK]\s*[-–])", ", ", q), name):
            pattern = (
                r"("
                + token
                + ")\\s+([1-9]\\d*(?:\\s*[-–]\\s*[1-9]\\d*)?)\\s*(?:-?(?:го|й|ый)\\s*)?разряд"
                "\\w*|([1-9]\\d*(?:\\s*[-–]\\s*[1-9]\\d*)?)\\s*(?:-?(?:го|й|ый)\\s*)?разряд"
                "\\w*\\s+(" + token + r")"
            )
            for m in re.finditer(pattern, clause, re.I):
                if match_words(name, m[1] or m[4]):
                    val = re.sub(r"\s+", "", m[2] or m[3]).replace("–", "-")
                    grades.append(int(val) if val.isdigit() else val)
            for m in re.finditer(
                r"(?<![\w.,-])(" + NUMTOKEN + r")\s+(" + token + r")", clause, re.I
            ):
                if match_words(name, m[2]):
                    val = m[1].lower()
                    counts.append(int(val) if val.isdigit() else NUMWORDS[val])
            # Shorthand lists: К-1, К-2 и К-3; repeated profession and role codes.
            for m in re.finditer(
                r"("
                + token
                + r")\s+([КK]\s*[-–]\s*\d+(?:(?:\s*[,;]\s*|\s+и\s+|\s+или\s+)[КK]\s*[-–]\s*\d+)*)",
                clause,
                re.I,
            ):
                if match_words(name, m[1]) and not re.search(r"\bили\b", m[2], re.I):
                    roles.update(re.findall(r"[КK]\s*[-–]\s*(\d+)", m[2], re.I))
        if roles:
            counts.append(len(roles))
        g, n = unique(grades), unique(counts)
        if g is not None:
            out["grade"] = g
        if n is not None:
            out["count"] = n
    elif not table:
        candidates = []
        bases = []
        for clause in local_clauses(q, name) if typ != "norm" else clauses(q):
            for m in MEASURE.finditer(clause):
                before = clause[: m.start()]
                after = clause[m.end() :]
                # A denominator must be anchored to the full named work phrase,
                # ending at the resource consumption predicate, not its first word.
                if re.search(r"(?:на|из расч[её]та(?: на)?)\s*$", before, re.I):
                    tail = re.split(
                        r"\b(?:расход\w*|требу\w*|необходим\w*|использу\w*|затрат\w*|применя\w*)\b|[,;:]",
                        after,
                        maxsplit=1,
                        flags=re.I,
                    )[0]
                    if match_words(work, tail):
                        bases.append((number(m[1]), unit_form(m[2])))
                    continue
                # Ranges and dimensions of a tool or operation are not amounts.
                if re.search(r"\d\s*[-–…]\s*$", before) or re.match(r"\s*[-–…]\s*\d", after):
                    continue
                if re.search(
                    "(?:длин\\w*|высот\\w*|толщин\\w*|ширин\\w*|диаметр\\w*|масс\\w*|размер"
                    "\\w*|температур\\w*)\\s*(?:до|от|не менее|не "
                    "более|[:=])?\\s*$",
                    before,
                    re.I,
                ):
                    continue
                if m[2].lower() in ("мм", "см") and typ != "norm":
                    continue
                # Do not interpret the work volume as resource consumption.
                if re.search(r"объ[её]м\s+[^;,.]{0,70}$", before, re.I) and match_words(
                    work, before
                ):
                    continue
                left = " ".join(before.split()[-4:])
                right = " ".join(after.split()[:4])
                direct = match_words(name, left + " " + right)
                norm = (
                    typ == "norm"
                    and re.search(r"норм|трудозатрат|затрат", clause, re.I)
                    and re.search(r"чел", m[2], re.I)
                )
                if direct or norm:
                    candidates.append((number(m[1]), unit_form(m[2])))
            if typ == "equipment":
                for m in re.finditer(
                    r"(?<![\w.,-])(" + NUMTOKEN + r")\s+([а-яё-]+(?:\s+[а-яё-]+){0,2})",
                    clause,
                    re.I,
                ):
                    if match_words(name, m[2]):
                        val = m[1].lower()
                        candidates.append(
                            (float(int(val) if val.isdigit() else NUMWORDS[val]), "шт.")
                        )
        value = unique(candidates)
        basis = unique(bases)
        if value and value[0] > 0:
            if typ == "equipment" and value[1] == "шт." and value[0].is_integer():
                out["count"] = int(value[0])
            else:
                out["quantity"], out["unit"] = value
        if basis and basis[0] > 0:
            out["per_quantity"], out["per_unit"] = basis
    if typ == "material" and "per_quantity" not in out and not table:
        caption = re.search(
            r"(?:потребность в материалах|расход материалов|норм[аы] расхода материалов)\s+на\s+("
            + NUMBER
            + r")\s*("
            + UNIT
            + r")\s+([^:;.]+)",
            heading,
            re.I,
        )
        if caption and match_words(work, caption[3]) and number(caption[1]) > 0:
            out.update(per_quantity=number(caption[1]), per_unit=unit_form(caption[2]))
    if not table:
        volumes = []
        for clause in local_clauses(q, work):
            for m in MEASURE.finditer(clause):
                pre = clause[: m.start()]
                post = clause[m.end() :]
                if re.search(r"(?:на|из расч[её]та(?: на)?)\s*$", pre, re.I):
                    continue
                # explicit volume label or a number attached directly to the named work
                if (
                    (re.search(r"объ[её]м\s+[^;,.]{0,70}$", pre, re.I) and match_words(work, pre))
                    or (re.search(r"в\s+объ[её]ме\s*$", pre, re.I) and match_words(work, pre))
                    or (
                        match_words(work, " ".join(post.split()[: len(work.split()) + 1]))
                        and re.search(
                            r"^(?:\s*(?:выполнить|выполнено|объ[её]м)\s*[:–-]?\s*)$", pre, re.I
                        )
                    )
                ):
                    volumes.append((number(m[1]), unit_form(m[2])))
        from nir_project._engine.context_graph import work_volume

        additional = work_volume(work, q)
        if additional:
            volumes.append(additional)
        volume = unique(volumes)
        if volume and volume[0] > 0:
            out["work_quantity"], out["work_unit"] = volume
    return out


def explicit_attributes(text: str) -> Record:
    """Work properties with units. Conflicting values remain unknown."""
    attrs: Record = {}
    for field, pattern, units in (
        ("thickness_mm", r"толщин", {"мм": 1, "см": 10, "м": 1000}),
        ("height_mm", r"высот", {"мм": 1, "см": 10, "м": 1000}),
        ("length", r"длин", {"мм": 0.001, "см": 0.01, "м": 1}),
        ("area", r"площад", {"м²": 1, "м2": 1}),
        ("volume", r"объ[её]м", {"м³": 1, "м3": 1}),
    ):
        vals = set()
        for m in re.finditer(
            pattern + r"\w*\s*[:=]?\s*(" + NUMBER + r")\s*(мм|см|м[²³23]?)(?![\w²³])", text, re.I
        ):
            if m[2].lower() in units:
                vals.add(number(m[1]) * units[m[2].lower()])
        if len(vals) == 1 and next(iter(vals)) > 0:
            attrs[field] = vals.pop()
    for key, yes, no in [
        ("reinforced", r"\b(?:с|и) армированием\b", r"\bбез армирования\b"),
        ("openings", r"\bс про[её]мами\b", r"\bбез про[её]мов\b"),
    ]:
        a, b = bool(re.search(yes, text, re.I)), bool(re.search(no, text, re.I))
        if a != b:
            attrs[key] = a
    for pat, val in [
        (r"под штукатурку", "под штукатурку"),
        (r"односторонн\w+\s+расшивк", "односторонняя расшивка швов"),
        (r"с расшивкой швов", "расшивка швов"),
    ]:
        if re.search(pat, text.replace("\xad", "").replace("од носторон", "односторон"), re.I):
            attrs["finish"] = val
            break
    return attrs


CONDITION = re.compile(r"\b(?:при|если|после|до|только|в случае|совместно с)\b", re.I)
ANAPHORA = re.compile(
    "^\\s*(?:при этом|для этой работы|для данной работы|для работы|для этого|при "
    "выполнении этой операции|эта операция|данная операция|эти работы|данные работы|такую "
    "работу|такие работы)\\b",
    re.I,
)
COMPETING = re.compile(r"\b(?:с помощью|посредством|через|с)\s+[а-яё-]+", re.I)
NEGATION = re.compile(r"\b(?:не допускается|запрещается|прекраща\w*|отменя\w*)\b", re.I)


def condition_supported(
    item: Record, condition: object, chunk: Record, evidence: str | None = None
) -> bool:
    if not isinstance(condition, str) or not condition.strip() or not CONDITION.search(condition):
        return False
    q = chunk["quote"]
    c = condition.strip()
    for s in clauses(q):
        if name_form(c) not in name_form(s) or NEGATION.search(s):
            continue
        if evidence is not None and name_form(c) not in name_form(evidence):
            continue
        if match_words(item["name"], s):
            # The subject of "after X" is not necessarily a resource in X.
            if re.search(r"\b(?:только\s+)?после\b", c, re.I):
                start = name_form(s).find(name_form(c))
                if start >= 0 and not match_words(item["work"], name_form(s)[:start]):
                    continue
            return True
        if match_words(item["work"], s) and (
            not COMPETING.search(s)
            or (
                re.search(r"\b(?:выполня\w*|осуществля\w*|производ\w*)\b", s, re.I)
                and re.search(r"\b(?:только после|при массе|при температуре)\b", c, re.I)
            )
        ):
            return True
        # Same sentence was divided by semicolon only when continuation explicitly refers.
        if (
            ANAPHORA.search(s)
            and len(
                [
                    p
                    for p in clauses(q)
                    if match_words(item["work"], p) and match_words(item["name"], p)
                ]
            )
            == 1
            and not COMPETING.search(s)
        ):
            return True
    for other in chunk.get("condition_context", []):
        if (
            name_form(c) in name_form(other)
            and (evidence is None or name_form(c) in name_form(evidence))
            and not NEGATION.search(other)
            and not COMPETING.search(other)
            and (
                match_words(item["work"], other)
                or re.search(
                    r"\b(?:все|всех|кажд\w*)\s+(?:перечисленн\w*\s+|указанн\w*\s+|следующ\w*\s+)?(?:работ\w*|операци\w*)",
                    other,
                    re.I,
                )
                or (
                    ANAPHORA.search(other)
                    and re.search(
                        r"\b(?:работ[уыа]|операци[юяи]|кладк[уаи]|выполня\w*|вед[еу]т|производ\w*)\b",
                        other,
                        re.I,
                    )
                )
            )
        ):
            return True
    return False


def properties(item: Record, chunk: Record) -> Record:
    from nir_project._engine.relation_validation import validate

    return validate(item, chunk)[0]


def attribute_updates(item: Record, edit: Record, chunk: Record) -> Record:
    evidence = edit.get("evidence")
    if not isinstance(evidence, str) or not evidence or evidence not in chunk["quote"]:
        return {}
    source = dict(chunk, quote=evidence)
    if not isinstance(chunk.get("content", chunk["quote"]), dict):
        source["content"] = evidence
    from nir_project._engine.relation_validation import evidence_candidates

    vals, _ = evidence_candidates(item, source)
    return {k: v for k, v in vals.items() if k in edit and edit[k] == v}
