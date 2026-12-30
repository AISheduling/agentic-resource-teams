"""Coordinate-verified source table structures, cross-page headers and row ownership.

Reading the extended source snapshot does not change the legacy B3 snapshot.
No model predictions, reference annotations or evaluator are inputs.
"""

from __future__ import annotations

import copy
import json
import re
from functools import cache
from pathlib import Path

from nir_project._engine.continuations import DITTO, chain, finish_chain, literal_proof
from nir_project._engine.operation_hierarchy import card_scope
from nir_project._engine.table_context import aligned, split_grid_words, table_maps
from nir_project._engine.table_frames import number
from nir_project.core import pdf_layout as layout
from nir_project.data_io import Record


@cache
def source_pages() -> Record:
    # Preserve the three-document legacy snapshot used by B3. The extended
    # source reader uses the full coordinate snapshot only for the outer card.
    full = json.loads(Path("data/prepared/pdf_layout.json").read_text(encoding="utf-8"))
    return {
        **layout.snapshot()["pages"],
        **{k: p for k, p in full["pages"].items() if k.startswith("SRC.TK_OUTER_3:")},
    }


@cache
def outer_maps() -> dict[tuple[int, int], tuple[str, dict[str, str], None, int, Record]]:
    result: dict[tuple[int, int], tuple[str, dict[str, str], None, int, Record]] = {}
    doc = "SRC.TK_OUTER_3"
    for page in range(1, 19):
        rows = source_pages().get(f"{doc}:{page}", {}).get("rows", [])
        head: Record | None = None
        variants: Record | None = None
        kind = ""
        for raw in rows:
            values = [layout.words_value(c["words"]).lower() for c in raw["cells"]]
            if head and head["table_id"] != raw["table_id"]:
                head, variants, kind = None, None, ""
            if (
                "наименование" in values
                and "количество по вариантам" in values
                and "назначение" in values
            ):
                head, variants, kind = raw, None, "equipment_variants"
                result[(page, raw["start"])] = ("header", {}, None, page, raw)
                continue
            if head and kind == "equipment_variants" and values == ["i", "ii"]:
                variants = raw
                result[(page, raw["start"])] = ("header", {}, None, page, head)
                continue
            if (
                any("наименование материала, полуфабриката" in t for t in values)
                and "потребное количество" in values
            ):
                head, variants, kind = raw, None, "material_statement"
                result[(page, raw["start"])] = ("header", {}, None, page, raw)
                continue
            if (
                head
                and kind == "material_statement"
                and any("единица измерения по нормам" in t for t in values)
            ):
                variants = raw
                result[(page, raw["start"])] = ("header", {}, None, page, head)
                continue
            if (
                head
                and kind == "material_statement"
                and variants
                and len(head["cells"]) == 4
                and len(variants["cells"]) == 3
            ):
                hcols, vcols = head["cells"], variants["cells"]
                grid = [
                    (hcols[0], "material"),
                    (hcols[1], "variant_code"),
                    (vcols[0], "work_unit"),
                    (vcols[1], "project_work_volume"),
                    (vcols[2], "consumption_rate"),
                    (hcols[3], "project_total"),
                ]
                roles = {}
                for c in raw["cells"]:
                    matches = [role for h, role in grid if aligned(c, h)]
                    if len(matches) == 1:
                        roles[c["column"]] = matches[0]
                if len(roles) == len(raw["cells"]) and "material" in roles.values():
                    result[(page, raw["start"])] = (kind, roles, None, page, head)
                continue
            if raw["kind"] == "header":
                if values and any("подлежащих контролю" in t for t in values):
                    head, kind = raw, "quality_control"
                elif values and any("комплекта машин" in t for t in values):
                    head, kind = raw, "equipment"
                elif values and any("наимено вание процесса" in t for t in values):
                    head, kind = raw, "labor_norm"
                result[(page, raw["start"])] = ("header", {}, None, page, head or raw)
                continue
            if head and kind == "equipment_variants" and variants:
                hcols, vcols = head["cells"], variants["cells"]
                if len(hcols) != 4 or len(vcols) != 2:
                    continue
                grid = [
                    (hcols[0], "equipment"),
                    (hcols[1], "designation"),
                    (vcols[0], "quantity_I"),
                    (vcols[1], "quantity_II"),
                    (hcols[3], "purpose"),
                ]
                roles = {}
                for c in raw["cells"]:
                    matches = [role for h, role in grid if aligned(c, h)]
                    if len(matches) == 1:
                        roles[c["column"]] = matches[0]
                if len(roles) == len(raw["cells"]):
                    k = "equipment_variants" if "equipment" in roles.values() else "continuation"
                    result[(page, raw["start"])] = (k, roles, None, page, head)
            elif (
                head
                and kind == raw["kind"]
                and kind in {"equipment", "quality_control", "labor_norm"}
            ):
                result[(page, raw["start"])] = (
                    kind,
                    {c["column"]: c["column"] for c in raw["cells"]},
                    None,
                    page,
                    head,
                )
    return result


def physical_row(row: Record, chunk: Record) -> Record | None:
    loc = row.get("text_locator")
    if not loc:
        return None
    a, b = loc["start"] + chunk["start"], loc["start"] + chunk["end"]
    found = [
        r
        for r in source_pages().get(f"{loc['doc_id']}:{loc['page']}", {}).get("rows", [])
        if r["start"] <= a < b <= r["end"]
        and (not chunk.get("table_id") or chunk["table_id"] == r["table_id"])
    ]
    return found[0] if len(found) == 1 else None


@cache
def header_bridge(doc: str, page: int, start: int) -> Record | None:
    """Trace a split textual header to its explicitly numbered next-page grid."""
    pages = layout.snapshot()["pages"]
    rows = pages.get(f"{doc}:{page}", {}).get("rows", [])
    raw = next((r for r in rows if r["start"] == start), None)
    if not raw:
        return None

    def numeric(r: Record) -> bool:
        values = [layout.words_value(c["words"]) for c in r["cells"]]
        return len(values) >= 5 and values == [str(i + 1) for i in range(len(values))]

    def connect(pg: int, h: Record, grid: Record, prefix: list[Record]) -> Record | None:
        if len(h["cells"]) != len(grid["cells"]) or not all(
            aligned(a, b) for a, b in zip(h["cells"], grid["cells"], strict=True)
        ):
            return None
        values = " ".join(layout.words_value(c["words"]) for c in h["cells"]).lower()
        if not (
            "наименование" in values
            and ("количество" in values or re.search(r"\bкол\.", values))
            and "назначение" in values
        ):
            return None
        suffix = []
        for r in prefix:
            if r["table_id"] != grid["table_id"] or len(r["cells"]) > 2:
                return None
            for c in r["cells"]:
                val = layout.words_value(c["words"])
                if not re.fullmatch(r"[а-яёА-ЯЁ, .–-]+", val):
                    return None
                if sum(aligned(c, x) for x in h["cells"]) != 1:
                    return None
                proof = literal_proof(doc, pg + 1, r, c["column"])
                if proof:
                    suffix.append(proof)
        return {
            "text_header": [literal_proof(doc, pg, h, c["column"]) for c in h["cells"]],
            "continued_header_cells": suffix,
            "numbered_grid": [literal_proof(doc, pg + 1, grid, c["column"]) for c in grid["cells"]],
            "context_only": True,
        }

    if numeric(raw) and page > 1:
        prior = pages.get(f"{doc}:{page - 1}", {}).get("rows", [])
        prefix = [r for r in rows if r["start"] < start]
        return connect(page - 1, prior[-1], raw, prefix) if prior else None
    if rows and raw == rows[-1]:
        nxt = pages.get(f"{doc}:{page + 1}", {}).get("rows", [])
        for i, r in enumerate(nxt[:3]):
            if numeric(r):
                return connect(page, raw, r, nxt[:i])
    return None


@cache
def volume_maps(doc: str) -> dict[tuple[int, int], tuple[str, dict[str, str], None, int, Record]]:
    """Recover work-volume grids across adjacent pages, never across sections."""
    output: dict[tuple[int, int], tuple[str, dict[str, str], None, int, Record]] = {}
    if doc != "SRC.TTK_WALLS":
        return output
    head: Record | None = None
    head_page = previous_page = ordinal = 0
    previous_table = ""
    for ident, data in sorted(
        layout.snapshot()["pages"].items(), key=lambda item: int(item[0].rsplit(":", 1)[1])
    ):
        d, p = ident.rsplit(":", 1)
        if d != doc:
            continue
        page = int(p)
        for raw in data["rows"]:
            values = [layout.words_value(c["words"]).lower() for c in raw["cells"]]
            if (
                len(values) == 5
                and "наименование видов работ" in values[1]
                and "единица измерения" in values[2]
                and "объем работ" in values[3]
            ):
                head, head_page, ordinal = raw, page, 0
                roles = dict(
                    zip(
                        (c["column"] for c in raw["cells"]),
                        ("row", "operation", "unit", "work_quantity", "note"),
                        strict=True,
                    )
                )
                output[(page, raw["start"])] = ("header", roles, None, page, raw)
                previous_page, previous_table = page, raw["table_id"]
                continue
            if head is None:
                continue
            if not (
                (page == previous_page and raw["table_id"] == previous_table)
                or page == previous_page + 1
                and raw == data["rows"][0]
            ):
                head = None
                continue
            roles = {}
            for c in raw["cells"]:
                matches = [i for i, h in enumerate(head["cells"]) if aligned(c, h)]
                if len(matches) == 1:
                    roles[c["column"]] = ("row", "operation", "unit", "work_quantity", "note")[
                        matches[0]
                    ]
            cells = {
                roles[c["column"]]: layout.words_value(c["words"])
                for c in raw["cells"]
                if c["column"] in roles
            }
            if ordinal == 0 and values == ["1", "2", "3", "4", "5"]:
                output[(page, raw["start"])] = ("header", roles, None, head_page, head)
            elif (
                len(roles) == len(raw["cells"])
                and cells.get("row") == str(ordinal + 1)
                and isinstance(cells.get("operation"), str)
                and re.search(r"[а-яё]{3}", cells["operation"], re.I)
                and cells.get("unit")
                and number(re.sub(r"(?<=\d),\s+(?=\d)", ",", cells.get("work_quantity", "")))
                is not None
            ):
                ordinal += 1
                output[(page, raw["start"])] = ("work_volume", roles, None, head_page, head)
            else:
                head = None
                continue
            previous_page, previous_table = page, raw["table_id"]
    return output


def volume_chain(doc: str, page: int, raw: Record) -> Record | None:
    maps = volume_maps(doc)
    current = maps.get((page, raw["start"]))
    if not current or current[0] != "work_volume":
        return None
    section = current[3], current[4]["start"]
    keys = [
        k
        for k, m in maps.items()
        if m[0] == "work_volume" and (m[3], m[4]["start"]) == section and k <= (page, raw["start"])
    ]
    steps: list[Record] = []
    for pg, start in sorted(keys, reverse=True):
        m = maps[(pg, start)]
        r = next(
            (x for x in layout.snapshot()["pages"][f"{doc}:{pg}"]["rows"] if x["start"] == start),
            None,
        )
        col = next((k for k, v in m[1].items() if v == "operation"), None)
        if not r or not col:
            return None
        p = literal_proof(doc, pg, r, col)
        if not p:
            return None
        steps.append(p)
        if not DITTO.match(p["text"]):
            return finish_chain(list(reversed(steps)))
    return None


def trailing_model_cell(doc: str, page: int, raw: Record) -> Record | None:
    """A clipped model/standard cell on the next page is continuation metadata."""
    pages = layout.snapshot()["pages"]
    rows = pages.get(f"{doc}:{page}", {}).get("rows", [])
    following = pages.get(f"{doc}:{page + 1}", {}).get("rows", [])
    if not rows or raw != rows[-1] or len(following) < 2:
        return None
    mapped = table_maps(doc).get((page, raw["start"]))
    if not mapped or mapped[0] != "equipment":
        return None
    last_model = next((c for c in raw["cells"] if mapped[1].get(c["column"]) == "model"), None)
    if not last_model or len(following[0]["cells"]) != 1:
        return None
    suffix = following[0]["cells"][0]
    if not aligned(suffix, last_model):
        return None
    value = layout.words_value(suffix["words"])
    if not re.fullmatch(r"(?:ГОСТ|ТУ)\s+[\d.−–*-]+", value, re.I):
        return None
    nextrow = table_maps(doc).get((page + 1, following[1]["start"]))
    if not nextrow or nextrow[0] != "equipment" or not isinstance(mapped[2], int):
        return None
    if nextrow[2] != mapped[2] + 1:
        return None
    return literal_proof(doc, page + 1, following[0], suffix["column"])


def source_row(row: Record, chunk: Record) -> Record:
    """Full row proofs with header, target-vs-context distinction and ditto chain.

    Inherited headers are linked by the existing coordinate-verified table map.
    Outside-target evidence can identify an operation/column, not introduce
    a new resource or quantity. Header and following page data never become
    target assertions.
    """
    raw = physical_row(row, chunk)
    if not raw:
        return {}
    loc = row["text_locator"]
    doc, page = loc["doc_id"], loc["page"]
    mapped = (
        (outer_maps().get((page, raw["start"])) if doc == "SRC.TK_OUTER_3" else None)
        or volume_maps(doc).get((page, raw["start"]))
        or table_maps(doc).get((page, raw["start"]))
    )
    roles = mapped[1] if mapped else {}
    cells: Record = {}
    for c in raw["cells"]:
        col = c["column"]
        proof = literal_proof(doc, page, raw, col)
        if proof:
            proof["inside_target"] = (
                loc["start"] + chunk["start"] <= proof["start"]
                and proof["end"] <= loc["start"] + chunk["end"]
            )
            cells[roles.get(col, col)] = proof
    if mapped and not roles and mapped[0] == "equipment" and len(raw["cells"]) == 1:
        recovered = split_grid_words(raw, mapped[4], raw["start"], raw["end"])
        if recovered:
            _, _, proofs = recovered
            cells = {
                p["column"]: dict(
                    p,
                    text=p["value"],
                    page=page,
                    doc_id=doc,
                    table_id=raw["table_id"],
                    inside_target=(
                        loc["start"] + chunk["start"] <= p["start"]
                        and p["end"] <= loc["start"] + chunk["end"]
                    ),
                )
                for p in proofs
            }
    out: Record = {
        "doc_id": doc,
        "page": page,
        "table_id": raw["table_id"],
        "start": raw["start"],
        "end": raw["end"],
        "cells": cells,
        "kind": mapped[0] if mapped else raw["kind"],
    }
    if mapped:
        head_page, head = mapped[3], mapped[4]
        headers = {}
        for hc in head["cells"]:
            col = hc["column"]
            p = literal_proof(doc, head_page, head, col)
            if p:
                headers[col] = p
        out["header"] = {"page": head_page, "table_id": head["table_id"], "cells": headers}
        out["column_roles"] = roles
        linked = header_bridge(doc, head_page, head["start"])
        if linked:
            out["header"]["adjacent_page_proof"] = linked
    following = trailing_model_cell(doc, page, raw)
    if following:
        out["following_page_model_context"] = following
    continuation = volume_chain(doc, page, raw) or chain(doc, page, raw)
    if continuation:
        out["continuation"] = continuation
    return out


def enrich(row: Record, chunks: list[Record]) -> list[Record]:
    output = copy.deepcopy(chunks)
    for c in output:
        if c.get("v195_norm"):
            continue
        scope = card_scope(row, c)
        if scope:
            c["source_operation_scope"] = scope
        physical = source_row(row, c)
        if physical:
            c["source_structure"] = physical
            # Reuse the original scope/column parsers; do not inject adjacent
            # data cells into the actual quote or overwrite verified scalars.
    return output


def outer_chunks(row: Record, chunks: list[Record]) -> list[Record]:
    """Recover complete physical rows instead of sentence-splitting a table."""
    loc = row.get("text_locator")
    if not loc or loc["doc_id"] != "SRC.TK_OUTER_3":
        return chunks
    ranges = []
    for raw in source_pages().get(f"SRC.TK_OUTER_3:{loc['page']}", {}).get("rows", []):
        m = outer_maps().get((loc["page"], raw["start"]))
        if not m or m[0] not in {
            "equipment_variants",
            "material_statement",
            "header",
            "continuation",
        }:
            continue
        a, b = max(0, raw["start"] - loc["start"]), min(len(row["text"]), raw["end"] - loc["start"])
        if a >= b:
            continue
        proof = source_row(row, {"start": a, "end": b, "table_id": raw["table_id"]})
        if not proof:
            continue
        kind = {"equipment_variants": "equipment", "material_statement": "materials"}.get(
            m[0], "non_assertion"
        )
        cells = {key: p["text"] for key, p in proof["cells"].items() if p["inside_target"]}
        missing = [key for key, p in proof["cells"].items() if not p["inside_target"]]
        ranges.append(
            {
                "start": a,
                "end": b,
                "kind": kind,
                "quote": row["text"][a:b],
                "table_id": raw["table_id"],
                "source_structure": proof,
                "content": {
                    "kind": kind,
                    "cells": cells,
                    "incomplete_columns": missing,
                    "quantity_columns": "I/II — альтернативы; расход и итог не смешивать.",
                },
            }
        )
    if not ranges:
        return chunks
    result = list(ranges)
    for c in chunks:
        pieces = [(c["start"], c["end"])]
        for t in ranges:
            next_pieces = []
            for a, b in pieces:
                if b <= t["start"] or a >= t["end"]:
                    next_pieces.append((a, b))
                else:
                    if a < t["start"]:
                        next_pieces.append((a, t["start"]))
                    if t["end"] < b:
                        next_pieces.append((t["end"], b))
            pieces = next_pieces
        for a, b in pieces:
            if (a, b) == (c["start"], c["end"]):
                result.append(c)
            elif row["text"][a:b].strip():
                quote = row["text"][a:b]
                result.append(dict(start=a, end=b, quote=quote, content=quote, kind="prose"))
    return [dict(c, span=i) for i, c in enumerate(sorted(result, key=lambda x: x["start"]), 1)]


def model_context(row: Record, chunks: list[Record]) -> list[Record]:
    """Expose verified row roles and the adjacent header as context, not claims."""
    if row.get("doc_id") not in {
        "SRC.TK_INNER_380",
        "SRC.TTK_WALLS",
        "SRC.TK_OUTER_3",
        "SRC.LABOR_7353",
    }:
        return chunks
    output = enrich(row, outer_chunks(row, chunks))
    for c in output:
        physical = c.get("source_structure") or {}
        content = c.get("content")
        if not isinstance(content, dict) or c.get("kind") == "non_assertion":
            continue
        if c.get("source_operation_scope"):
            content["source_operation_scope"] = c["source_operation_scope"]
        if not physical:
            continue
        if physical.get("kind") == "header":
            c["kind"] = "non_assertion"
            continue
        if physical.get("continuation") and not c.get("v1912_continuation"):
            c["v1912_continuation"] = content["v1912_continuation"] = physical["continuation"]
        if physical.get("kind") == "work_volume" and c.get("kind") == "unclassified":
            c["kind"] = content["kind"] = "work_volume"
            content["cells"] = {
                k: p["text"] for k, p in physical["cells"].items() if p.get("inside_target")
            }
            content["incomplete_columns"] = [
                k for k, p in physical["cells"].items() if not p.get("inside_target")
            ]
        # The existing typed cells remain authoritative; add only verified local
        # columns missing from the parser, never an adjacent page's values.
        if physical.get("column_roles") or physical.get("kind") == "equipment":
            recovered = {
                k: p["text"]
                for k, p in physical["cells"].items()
                if p.get("inside_target")
                and k not in content.get("cells", {})
                and not k.startswith("column_")
            }
            if recovered:
                content["source_local_columns"] = recovered
        next_cell = physical.get("following_page_model_context")
        if next_cell:
            content["following_page_model_context"] = {
                "page": next_cell["page"],
                "text": next_cell["text"],
                "context_only": True,
            }
        bridge = physical.get("header", {}).get("adjacent_page_proof")
        if bridge:
            content["source_header_context"] = {
                "page": physical["header"]["page"],
                "columns": [p["text"] for p in bridge["text_header"] if p],
                "continuation": [p["text"] for p in bridge["continued_header_cells"]],
                "context_only": True,
            }
    return output
