"""Classical lexical baseline. Conservative rules; no model or gold access."""

import argparse
import re
import time
from pathlib import Path

from nir_project.data_io import Record, method_input, prediction_record, read_jsonl, write_jsonl
from nir_project.extraction.normalization import load_dictionary, normalize_unit, parse_number
from nir_project.extraction.schema import validate


def extract(row: Record) -> list[Record]:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    results = []
    for row in read_jsonl(a.input):
        started = time.perf_counter()
        try:
            result = prediction_record(row, extract(row))
        except (ValueError, KeyError, TypeError) as exc:
            result = dict(fragment_id=row["fragment_id"], relations=[], error=str(exc))
        result.update(
            configuration="B3",
            elapsed_seconds=time.perf_counter() - started,
            input_tokens=0,
            output_tokens=0,
        )
        results.append(result)
    write_jsonl(a.output, results)


if __name__ == "__main__":
    main()
