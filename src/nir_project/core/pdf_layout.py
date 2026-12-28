"""Source-coordinate table rows. The snapshot is source-only and runs without PDF packages."""

import hashlib
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

SNAPSHOT = Path("data/prepared/text_layout.json")
Record = dict[str, Any]


def clean(text: str) -> str:
    return " ".join(re.sub(r"\xad\s*", "", text).split())


@cache
def snapshot() -> Record:
    return dict(json.loads(SNAPSHOT.read_text(encoding="utf-8")))


@cache
def pages() -> dict[tuple[str, int], str]:
    mapping = json.loads(Path("configs/corpus_map.json").read_text(encoding="utf-8"))
    out = {}
    for doc, path in mapping.items():
        parts = re.split(
            r"--- PDF PAGE (\d+) ---", (Path("data/corpus") / path).read_text(encoding="utf-8")
        )
        for n, t in zip(parts[1::2], parts[2::2], strict=True):
            out[(doc, int(n))] = " ".join(t.split())
    return out


def words_value(words: list[Record]) -> str:
    return clean(" ".join(w["text"] for w in words))


def canonical_cell(column: str, value: str, visual: str | None) -> str:
    if visual:
        return visual
    if column == "unit":
        value = re.sub(r"^([23])\s*м$", r"м\1", value)
        value = value.replace("м3", "м³").replace("м2", "м²")
        # A plain м is ambiguous in these OCR tables. Preserve as an unresolved value
        # rather than silently treating quantities of volume as length.
    if column in {
        "quantity",
        "work_quantity",
        "time_norm",
        "labor_cost_person_hour",
        "labor_cost_person_min",
        "duration_min",
    }:
        value = re.sub(r"(?<=\d)[,.]\s+(?=\d)", lambda m: m[0].strip(), value)
    return value


def values(row: Record, a: int, b: int) -> tuple[Record, list[str], list[Record]]:
    cells: dict[str, str] = {}
    incomplete = []
    evidence = []
    for c in row["cells"]:
        key = c["column"]
        if key == "timeline":
            continue
        ws = [w for w in c["words"] if w["start"] >= a and w["end"] <= b]
        if len(ws) != len(c["words"]):
            incomplete.append(key)
        if not ws:
            continue
        # Do not present a truncated numeric/measurement cell as complete.
        if len(ws) != len(c["words"]) and key not in {
            "operation",
            "parameter",
            "material",
            "equipment",
            "method_and_tools",
            "performers",
            "purpose",
            "note",
            "characteristics",
        }:
            continue
        value = canonical_cell(
            key, words_value(ws), c.get("visual_value") if len(ws) == len(c["words"]) else None
        )
        if key == "unit" and value == "м":
            incomplete.append("unit:degree_unknown")
            value = "м (степень не подтверждена)"
        if key in cells and cells[key] != value:
            if key in ("labor_cost_person_min", "labor_cost_person_hour") and key not in incomplete:
                cells[key] += " " + value
            else:
                incomplete.append(key)
                cells.pop(key, None)
        elif key not in incomplete or key in (
            "operation",
            "parameter",
            "material",
            "equipment",
            "method_and_tools",
            "performers",
            "purpose",
            "note",
            "characteristics",
        ):
            cells[key] = value
        evidence.append(
            dict(
                column=key,
                bbox=c["bbox"],
                start=min(w["start"] for w in ws),
                end=max(w["end"] for w in ws),
                value=value,
                visual_verification=c.get("visual_verification"),
            )
        )
    return cells, incomplete, evidence


def header_row(row: Record, cells: Record) -> bool:
    v = str(cells.get("row", ""))
    if cells and all(
        str(x).strip(" .").lower()
        in {"количество", "ед. изм", "кол", "марка", "наименование", "тчик, номер рабочего чертежа"}
        for x in cells.values()
    ):
        return True
    if re.search(r"№|п/п|^N", v, re.I):
        return True
    if cells and all(str(x).isdigit() for x in cells.values()):
        nums = list(map(int, cells.values()))
        return nums == list(range(1, len(nums) + 1))
    if set(cells) == {"row"}:
        return True
    return (
        row["kind"] == "temperature_conditions"
        and any("температура" in str(x).lower() for x in cells.values())
        and not re.search(r"\d", " ".join(str(x) for x in cells.values()))
    )


def previous_operation(
    page_rows: list[Record], index: int, row: Record, doc: str, page: int
) -> Record | None:
    # Follow the nearest earlier complete operation in the same kind of table.
    # Do not inherit quantities, units or objects from the previous row.
    prev = [
        (r, page)
        for r in page_rows[:index]
        if r["kind"] == row["kind"] and r["table_id"] == row["table_id"]
    ]
    if page > 1:
        prev = [
            (r, page - 1)
            for r in snapshot()["pages"].get(f"{doc}:{page - 1}", {}).get("rows", [])
            if r["kind"] == row["kind"]
        ] + prev
    for r, p in reversed(prev):
        c = next((x for x in r["cells"] if x["column"] == "operation"), None)
        if c:
            t = words_value(c["words"])
            if not t.lower().startswith("то же") and "наименование" not in t.lower() and t:
                return dict(
                    text=t,
                    page=p,
                    start=min(w["start"] for w in c["words"]),
                    end=max(w["end"] for w in c["words"]),
                    bbox=c["bbox"],
                )
    return None


def segments(row: Record) -> list[Record]:
    text = row["text"]
    loc = row.get("text_locator")
    result: list[Record] = []
    cursor = 0

    def append(a: int, b: int, content: Any, **kw: Any) -> None:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            result.append(
                dict(span=len(result) + 1, start=a, end=b, quote=text[a:b], content=content, **kw)
            )

    def prose(a: int, b: int) -> None:
        for m in re.finditer(
            r".+?(?:(?<=[!?])\s+|(?<=[а-яё]\.)\s+(?=[А-ЯЁ])|\n+|$)", text[a:b], re.S
        ):
            start, end = a + m.start(), a + m.end()
            q = clean(text[start:end])
            if q:
                kind = (
                    "non_assertion"
                    if re.match(r"^(?:Б[•.]?сего|[Ии]того|[Вв]сего):", q)
                    or re.fullmatch(r"https?://\S+", q)
                    else "prose"
                )
                append(start, end, q, kind=kind)

    if loc:
        doc, page, a, b = loc["doc_id"], loc["page"], loc["start"], loc["end"]
        snap = snapshot()["pages"].get(f"{doc}:{page}")
        if snap:
            original = pages()[doc, page]
            if (
                original[a:b] != text
                or hashlib.sha256(original.encode()).hexdigest() != snap["sha256"]
            ):
                raise ValueError("PDF snapshot does not match the corpus")
            for i, r in enumerate(snap["rows"]):
                if r["end"] <= a or r["start"] >= b:
                    continue
                start = max(0, r["start"] - a)
                end = min(len(text), r["end"] - a)
                if end <= cursor:
                    continue
                # Overlapping OCR intervals cannot justify a complete row. Clip and mark it.
                clipped = start < cursor
                start = max(cursor, start)
                prose(cursor, start)
                cells, missing, proof = values(r, a + start, a + end)
                kind = r["kind"]
                if not cells or header_row(r, cells):
                    append(
                        start,
                        end,
                        {"kind": "header", "cells": cells},
                        kind="non_assertion",
                        table_id=r["table_id"],
                    )
                else:
                    content = {"kind": kind, "cells": cells}
                    if clipped or missing or start > r["start"] - a or end < r["end"] - a:
                        content["partial"] = True
                        if missing:
                            content["incomplete_columns"] = missing
                    prior = None
                    if str(cells.get("operation", "")).lower().startswith("то же"):
                        prior = previous_operation(snap["rows"], i, r, doc, page)
                        if prior:
                            content["prior_operation"] = prior["text"]
                    # For a fragment starting mid-row, earlier operation is context, never a
                    # new quantity.
                    if any(k in missing and not cells.get(k) for k in ("operation", "parameter")):
                        c = next(
                            (
                                c
                                for c in r["cells"]
                                if c["column"] in ("operation", "parameter")
                                and all(w["end"] <= a + start for w in c["words"])
                            ),
                            None,
                        )
                        if c:
                            prior = dict(
                                text=words_value(c["words"]),
                                page=page,
                                start=c["words"][0]["start"],
                                end=c["words"][-1]["end"],
                                bbox=c["bbox"],
                            )
                            content["prior_operation"] = prior["text"]
                    header_sources = []
                    if kind in ("labor_norm", "work_volume"):
                        for h in snap["rows"][:i]:
                            if h["table_id"] != r["table_id"] or h["end"] > r["start"]:
                                continue
                            hc, hm, _ = values(h, h["start"], h["end"])
                            if hm or not header_row(h, hc):
                                continue
                            header_text = original[h["start"] : h["end"]]
                            if re.search(
                                r"объ[её]м\s+(?:выполняемых\s+)?работ|единиц\w*\s+измерения\s+работ",
                                header_text,
                                re.I,
                            ):
                                header_sources.append(
                                    dict(
                                        quote=header_text,
                                        doc_id=doc,
                                        page=page,
                                        start=h["start"],
                                        end=h["end"],
                                        table_id=r["table_id"],
                                    )
                                )
                    append(
                        start,
                        end,
                        content,
                        kind=kind,
                        pdf_cells=proof,
                        prior_operation=prior,
                        table_id=r["table_id"],
                        verified_headers=header_sources,
                    )
                cursor = end
    prose(cursor, len(text))
    return result
