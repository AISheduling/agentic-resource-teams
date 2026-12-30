"""Independent, conservative source evidence for work attributes."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from nir_project.core.normalization import clean, normalize_unit
from nir_project.data_io import Record

NUM = r"\d+(?:[,.]\d+)?"
UNIT = r"(?:м[²³23]|мм|см|м|шт\.?|кг|т|л|чел\.-ч)"


def norm(s: str) -> str:
    return clean(s.replace("\xad", "").replace("ё", "е"))


def matches(name: str, text: str) -> bool:
    words = re.findall(r"[а-яa-z0-9]+", norm(name))
    t = norm(text)
    return bool(words) and all(
        re.search(r"\b" + re.escape(w[: max(3, len(w) - 2)]) + r"\w*", t) for w in words
    )


def extract(item: Record, chunk: Record) -> defaultdict[Any, list[tuple[Any, Any]]]:
    work = item["work"]
    name = item["name"]
    q = chunk["quote"]
    c = chunk.get("content")
    cells = c.get("cells", {}) if isinstance(c, dict) else {}
    missing = set(c.get("incomplete_columns", [])) if isinstance(c, dict) else set()
    cells = {k: str(v) for k, v in cells.items() if k not in missing and v is not None}
    candidates = defaultdict(list)

    def add(k: str, v: object, s: str) -> None:
        candidates[k].append((v, s))

    texts = [q, chunk.get("work_context") or "", *chunk.get("condition_context", [])]
    for text in texts:
        active = False
        for s in re.split(r";|\n|(?<=[.!?])\s+(?=[А-ЯЁ])", text):
            named = matches(work, s)
            anaph = bool(
                re.match(
                    "\\s*(?:при этом|для (?:этой|данной) работы|эта операция|данная "
                    "операция|объем этой работы|объём этой "
                    "работы)",
                    s,
                    re.I,
                )
            )
            active = named or (active and anaph)
            if not active:
                continue
            dimensions: list[tuple[str, str, dict[str, float]]] = [
                ("thickness_mm", "толщин", {"мм": 1, "см": 10, "м": 1000}),
                ("height_mm", "высот", {"мм": 1, "см": 10, "м": 1000}),
                ("length", "длин", {"мм": 0.001, "см": 0.01, "м": 1}),
            ]
            for field, label, factors in dimensions:
                for m in re.finditer(
                    label
                    + r"\w*\s*(?:составляет|равна|равной|[:=])?\s*("
                    + NUM
                    + r")\s*(мм|см|м)\b",
                    s,
                    re.I,
                ):
                    add(
                        "attributes." + field,
                        float(m[1].replace(",", ".")) * factors[m[2].lower()],
                        s,
                    )
            for field, yes, no in [
                ("reinforced", r"\b(?:с|и) армированием\b", r"\bбез армирования\b"),
                ("openings", r"\bс про[её]мами\b", r"\bбез про[её]мов\b"),
            ]:
                for enabled, pat in [(True, yes), (False, no)]:
                    if re.search(pat, s, re.I):
                        add("attributes." + field, enabled, s)
            for pat, val in [
                (r"под штукатурку", "под штукатурку"),
                (r"односторонн\w+\s+расшивк", "односторонняя расшивка швов"),
                (r"с расшивкой швов", "расшивка швов"),
            ]:
                if re.search(pat, s, re.I):
                    add("attributes.finish", val, s)
            for m in re.finditer(
                r"\bобъ[её]м\s+[^;,.]{0,85}?(?:составляет|равен|[:=—])\s*("
                + NUM
                + r")\s*("
                + UNIT
                + r")(?=\s|[.,;)]|$)",
                s,
                re.I,
            ):
                if not re.search(r"расход|норм[аы]|потребность", s[: m.start()], re.I):
                    add("work_quantity", float(m[1].replace(",", ".")), s)
                    add("work_unit", normalize_unit(m[2]), s)
            supplied = item.get("conditions")
            if (
                isinstance(supplied, str)
                and norm(supplied) in norm(s)
                and not re.search(r"не допускается|запрещается", s, re.I)
                # Resource-specific predicates require the resource itself.
                and (not re.search(r"использу|применя|требу", s, re.I) or matches(name, s))
            ):
                add("conditions", supplied, s)
    if cells.get("work_quantity") and re.fullmatch(NUM, cells["work_quantity"]):
        add("work_quantity", float(cells["work_quantity"].replace(",", ".")), q)
    if cells.get("work_unit") and re.fullmatch(UNIT, cells["work_unit"], re.I):
        add("work_unit", normalize_unit(cells["work_unit"]), q)
    if "work_unit" not in missing and "unit" not in missing and cells.get("work_quantity"):
        for h in chunk.get("table_header_context", []):
            for m in re.finditer(
                r"(?:объ[её]м\s+работ|единица\s+измерения\s+работ)\s*[,:(\[]?\s*("
                + UNIT
                + r")(?=\s|[),.;\]]|$)",
                h,
                re.I,
            ):
                add("work_unit", normalize_unit(m[1]), h)
    return candidates


def decisions(item: Record, chunk: Record) -> tuple[Record, list[Record]]:
    out = {}
    audit = []
    for field, entries in extract(item, chunk).items():
        vals = {v for v, s in entries}
        before = (
            (item.get("attributes") or {}).get(field.split(".", 1)[1])
            if field.startswith("attributes.")
            else item.get(field)
        )
        after = next(iter(vals)) if len(vals) == 1 else None
        status = (
            "ambiguous"
            if len(vals) > 1
            else "confirmed"
            if before == after
            else "source_added"
            if before is None
            else "contradicted"
        )
        audit.append(
            dict(
                field=field,
                before=before,
                after=after,
                status=status,
                evidence=[s for v, s in entries],
            )
        )
        if after is not None:
            out[field] = after
    return out, audit
