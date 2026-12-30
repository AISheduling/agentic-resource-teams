"""Source-only table recovery shared by B0--B3. No derived relations."""

from __future__ import annotations

import copy
import re

from nir_project._engine.norm_geometry import proof
from nir_project._engine.table_context import split_grid_words, table_maps
from nir_project._engine.table_frames import material_scope, open_rows, wrap
from nir_project.core import pdf_layout as layout
from nir_project.data_io import Record


def content_chunk(c: Record, kind: str, cells: Record, **extra: object) -> Record:
    r = dict(c, kind=kind, content={"kind": kind, "cells": cells, **extra})
    r["v199_source_layout"] = True
    return r


def raw_repair(row: Record, c: Record) -> Record:
    loc = row.get("text_locator")
    if not loc or c["kind"] == "gesn_norm":
        return c
    doc, pg = loc["doc_id"], loc["page"]
    a, b = loc["start"] + c["start"], loc["start"] + c["end"]
    raw_rows = layout.snapshot()["pages"].get(f"{doc}:{pg}", {}).get("rows", [])
    matches = [
        r
        for r in raw_rows
        if r["start"] <= a < b <= r["end"] and r["table_id"] == c.get("table_id")
    ]
    if len(matches) != 1:
        return c
    raw = matches[0]
    if c["kind"] == "labor_norm":
        r = copy.deepcopy(c)
        d = r["content"]
        for cell in raw["cells"]:
            key = cell["column"]
            if key not in {"operation", "unit"} or key in d.get("incomplete_columns", []):
                continue
            if not all(a <= w["start"] < w["end"] <= b for w in cell["words"]):
                continue
            value, edits = wrap(cell)
            if edits:
                if key == "unit":
                    value = re.sub(
                        r"м([23])\b", lambda m: "м" + ("²" if m[1] == "2" else "³"), value
                    )
                d["cells"][key] = value
                d.setdefault("word_wrap_repairs", []).extend(edits)
                r["v199_source_layout"] = True
        return r
    mapping = table_maps(doc).get((pg, raw["start"]))
    if mapping and mapping[0] == "equipment" and not mapping[1]:
        restored = split_grid_words(raw, mapping[4], a, b)
        if restored:
            cells, missing, evidence = restored
            r = content_chunk(
                c,
                "equipment",
                cells,
                incomplete_columns=missing,
                header_evidence=proof(doc, mapping[3], mapping[4]["start"], mapping[4]["end"]),
            )
            r["pdf_cells"] = evidence
            return r
    if (
        mapping
        and c["kind"] == "quality_control"
        and "parameter" in c["content"].get("incomplete_columns", [])
    ):
        candidates = []
        for cell in raw["cells"]:
            if mapping[1].get(cell["column"]) != "parameter":
                continue
            ws = [w for w in cell["words"] if a <= w["start"] < w["end"] <= b]
            if not ws or ws[-1]["end"] != cell["words"][-1]["end"]:
                continue
            value = layout.words_value(ws)
            if re.match(r"\d+\.\d+\.?\s*[а-яё]", value, re.I):
                candidates.append(value)
        if len(candidates) == 1:
            r = copy.deepcopy(c)
            r["content"]["cells"]["parameter"] = candidates[0]
            r["content"]["incomplete_columns"].remove("parameter")
            r["v199_source_layout"] = True
            return r
    if c["kind"] != "prose" or a != raw["start"] or b != raw["end"]:
        return c
    # Header with quantities split by variant: use actual child column
    # header, never treat a blank neighboring column as a zero.
    prev = [r for r in raw_rows if r["table_id"] == raw["table_id"] and r["start"] < a]
    for h in reversed(prev):
        hs = {x["column"]: layout.words_value(x["words"]).casefold() for x in h["cells"]}
        if not (
            {"наименование", "назначение"} <= set(hs.values())
            and any("количество по вариантам" in x for x in hs.values())
        ):
            continue
        role = {v: k for k, v in hs.items()}
        cells = {x["column"]: x for x in raw["cells"]}
        if not all(role[k] in cells for k in ("наименование", "назначение")):
            return c
        d = {
            "equipment": wrap(cells[role["наименование"]])[0],
            "purpose": wrap(cells[role["назначение"]])[0],
        }
        model = next((k for k, v in hs.items() if v.startswith("марка")), None)
        if model in cells:
            d["model"] = layout.words_value(cells[model]["words"])
        sub = next(
            (
                r
                for r in prev
                if r["start"] >= h["end"]
                and all(re.fullmatch(r"[IVX]+", layout.words_value(x["words"])) for x in r["cells"])
            ),
            None,
        )
        amounts = {}
        if sub:
            for x in sub["cells"]:
                if x["column"] in cells:
                    amounts[layout.words_value(x["words"])] = layout.words_value(
                        cells[x["column"]]["words"]
                    )
        if amounts and len(set(amounts.values())) == 1 and next(iter(amounts.values())).isdigit():
            d["quantity"] = next(iter(amounts.values()))
        return content_chunk(
            c,
            "equipment",
            d,
            variant_counts=amounts,
            header_evidence=proof(doc, pg, h["start"], h["end"]),
        )
    return c


def open_chunk(row: Record, c: Record, raw: Record) -> Record:
    d = dict(raw["cells"])
    d[raw["kind"]] = d.pop("name")
    provenance = {"pdf_header_bbox": raw["header"], "pdf_cell_bboxes": raw["geometry"]}
    if raw["kind"] == "material":
        scope = material_scope(row, raw)
        if scope:
            _, base, unit, heading = scope
            provenance.update(operation_context=heading, base_quantity=base, base_unit=unit)
    return content_chunk(c, raw["kind"], d, **provenance)


def repair(row: Record, chunks: list[Record]) -> list[Record]:
    loc = row.get("text_locator") or {}
    recovered = open_rows(row)
    out = []
    for c in chunks:
        owned = [
            r
            for r in recovered
            if loc["start"] + c["start"] <= r["start"] < r["end"] <= loc["start"] + c["end"]
        ]
        if not owned or c["kind"] not in {"prose", "non_assertion", "unclassified"}:
            out.append(raw_repair(row, c))
            continue
        start = c["start"]
        for r in sorted(owned, key=lambda x: x["start"]):
            a, b = r["start"] - loc["start"], r["end"] - loc["start"]
            if a < start:
                raise ValueError("Overlapping catalogue rows")
            if row["text"][start:a].strip():
                q = row["text"][start:a]
                out.append(dict(c, start=start, end=a, quote=q, content=q, kind="prose"))
            out.append(open_chunk(row, dict(c, start=a, end=b, quote=r["quote"]), r))
            start = b
        if row["text"][start : c["end"]].strip():
            q = row["text"][start : c["end"]]
            out.append(dict(c, start=start, quote=q, content=q, kind="prose"))
    for n, c in enumerate(out, 1):
        c["span"] = n
    return out
