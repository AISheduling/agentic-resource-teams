"""Source-only scoped candidates. Ambiguous values are never guessed."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from nir_project._engine.evidence_alignment import NUM, UNIT, matches
from nir_project.core.normalization import normalize_unit
from nir_project.data_io import Record


def candidates(item: Record, chunk: Record) -> defaultdict[Any, list[tuple[Any, Any]]]:
    out = defaultdict(list)

    def add(k: str, v: object, s: str) -> None:
        out[k].append((v, s))

    # Explicit local definitions only; do not expand globally ambiguous abbreviations.
    texts = [chunk["quote"], *chunk.get("condition_context", [])]
    aliases: dict[str, set[str]] = {}
    for s in texts:
        for m in re.finditer(r"([А-Яа-яёЁ][а-яё]+(?:\s+[а-яё]+){1,4})\s*\(([А-ЯЁ]{2,6})\)", s):
            aliases.setdefault(m[2], set()).add(m[1])

    def named(name: str, s: str) -> bool:
        return matches(name, s) or any(
            len(v) == 1 and matches(name, next(iter(v))) and re.search(r"\b" + k + r"\b", s)
            for k, v in aliases.items()
        )

    for text in texts:
        active = False
        for s in re.split(r";|\n|(?<=[.!?])\s+(?=[А-ЯЁ])", text):
            explicit = named(item["work"], s)
            continuation = bool(
                re.match(
                    "\\s*(?:при этом|эта работа|данная работа|для этой работы|для данной "
                    "операции|указанная операция)\\b",
                    s,
                    re.I,
                )
            )
            active = explicit or (active and continuation)
            if not active:
                continue
            if re.search(r"запрещ|не допуска|другая операция", s, re.I):
                continue
            for m in re.finditer(
                r"\b(?:объ[её]м|площадь)\s+(?:[^;,.]{0,65}?)\s*(?:составляет|равен|равна|[:=])\s*("
                + NUM
                + r")\s*("
                + UNIT
                + r")(?=\s|[.,;)]|$)",
                s,
                re.I,
            ):
                if re.search(r"расход|потребность|норм[аы]", m[0], re.I):
                    continue
                add("work_quantity", float(m[1].replace(",", ".")), s)
                add("work_unit", normalize_unit(m[2]), s)
            # A range is not a scalar. Preserve explicit supplied structured values only.
            for key, label in [("thickness_mm", "толщин"), ("height_mm", "высот")]:
                for m in re.finditer(
                    label
                    + r"\w*\s*(?:от\s*)?("
                    + NUM
                    + r")\s*(?:[-–—]|до)\s*("
                    + NUM
                    + r")\s*(мм|см|м)\b",
                    s,
                    re.I,
                ):
                    factor = {"мм": 1, "см": 10, "м": 1000}[m[3].lower()]
                    val = [float(m[i].replace(",", ".")) * factor for i in (1, 2)]
                    if (item.get("attributes") or {}).get(key) == val:
                        add("attributes." + key, val, s)
            supplied = item.get("conditions")
            if (
                isinstance(supplied, str)
                and supplied in s
                and (not re.search(r"применя|использу|требу", s, re.I) or named(item["name"], s))
            ):
                add("conditions", supplied, s)
    return out


def header_path(target: Record, headers: list[Record]) -> list[Record]:
    """Only geometrically containing header cells, in the same table, above target."""
    x0, y0, x1, _ = target["bbox"]
    center = (x0 + x1) / 2
    return sorted(
        [
            h
            for h in headers
            if h["table_id"] == target["table_id"]
            and h["bbox"][0] <= center <= h["bbox"][2]
            and h["bbox"][3] <= y0
        ],
        key=lambda h: h["bbox"][1],
    )
