"""Coordinate-verified continuation context; no reference annotations."""

# ruff: noqa: E501  # Literal model prompts and source-pattern contracts.
from __future__ import annotations

import copy
import re
from typing import Any

from nir_project.core import pdf_layout as layout
from nir_project.core.canonical_naming import work_parts
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.data_io import Record

DITTO = re.compile(r"^то\s+же\b[\s,.:–-]*", re.I)
ANAPHOR = re.compile(
    r"^(?:при этом|для этого|данн(?:ая|ой|ую) операция|эта операция|затем)\b", re.I
)
TRANSPORT = re.compile(r"^(подача|доставка|перемещение|перегрузка|транспортирование)\b")
METHOD = re.compile(
    r"\s+(?:на поддон\w*|в ящик\w*|с помощью|посредством|башенн\w*\s+кран\w*|вручную|при |на рабочие места)\b|\s+(?:по|до)\s+\d"
)
THICKNESS = re.compile(r"толщиной\s+\d+(?:[,.]\d+)?\s*(?:мм|см|м)\b")
TOOL = re.compile(r"\b(?:башенн\w*|автомобильн\w*)\s+кран\w*|\bподдон\w*|\bвручную\b", re.I)


def cell(row: Record, column: str) -> str:
    cells = [c for c in row.get("cells", []) if c["column"] == column and c["words"]]
    return layout.words_value(cells[0]["words"]) if len(cells) == 1 else ""


def ordinal(raw: Record) -> None | int:
    s = cell(raw, "row").strip(". ")
    return int(s) if s.isdigit() else None


def geometry(raw: Record) -> dict[Any, tuple[Any, Any]]:
    return {c["column"]: (c["bbox"][0], c["bbox"][2]) for c in raw["cells"] if c.get("bbox")}


def compatible_tables(left: Record, right: Record) -> bool:
    """Across a page break require row sequence and same column geometry.
    Matching table kind alone is insufficient (independent schedules repeat).
    """
    left_ordinal = ordinal(left)
    if left["kind"] != right["kind"] or left_ordinal is None or ordinal(right) != left_ordinal + 1:
        return False
    a, b = geometry(left), geometry(right)
    common = set(a) & set(b)
    return (
        {"row", "operation"} <= common
        and len(common) >= 3
        and all(max(abs(x - y) for x, y in zip(a[k], b[k], strict=False)) <= 4 for k in common)
    )


def previous_raw(doc: str, page: int, raw: Record) -> tuple[int, Any] | None:
    pages = layout.snapshot()["pages"]
    rows = pages.get(f"{doc}:{page}", {}).get("rows", [])
    before = [r for r in rows if r["end"] <= raw["start"] and ordinal(r) is not None]
    if before:
        r = before[-1]
        previous_ordinal = ordinal(r)
        if (
            r["table_id"] == raw["table_id"]
            and r["kind"] == raw["kind"]
            and previous_ordinal is not None
            and ordinal(raw) == previous_ordinal + 1
        ):
            return page, r
        return None
    if page <= 1:
        return None
    before = [
        r for r in pages.get(f"{doc}:{page - 1}", {}).get("rows", []) if ordinal(r) is not None
    ]
    if before and compatible_tables(before[-1], raw):
        return page - 1, before[-1]
    return None


def literal_proof(doc: str, page: int, raw: Record, column: str = "operation") -> None | Record:
    cells = [c for c in raw["cells"] if c["column"] == column and c["words"]]
    if len(cells) != 1:
        return None
    ws = cells[0]["words"]
    return dict(
        doc_id=doc,
        page=page,
        start=min(w["start"] for w in ws),
        end=max(w["end"] for w in ws),
        text=layout.words_value(ws),
        bbox=cells[0]["bbox"],
        table_id=raw["table_id"],
    )


def resolve_ditto(parent: str, local: str) -> str:
    """Inherit action separately; replace explicit object/qualifier, not numbers.
    Keep inherited tools separate from the work label and all current row values.
    """
    p = name_form(parent)
    suffix = DITTO.sub("", name_form(local)).strip()
    if not suffix:
        return p
    if THICKNESS.match(suffix):
        if THICKNESS.search(p):
            return THICKNESS.sub(lambda _: suffix, p, count=1)
        return p + " " + suffix
    if re.match(r"^(?:глухих|с проемами|без проемов)\b", suffix):
        p = re.sub(
            r"\s+(?:с проемами(?: под штукатурку)?|без проемов|глухих(?: по торцам секции)?)", "", p
        )
        return p + " " + suffix
    if re.match(r"^(?:при |после |вручную|с помощью|посредством|на высоте)", suffix):
        # A local qualifier supersedes the same type of inherited qualifier.
        if suffix.startswith(("при ", "после ", "на высоте")):
            p = re.split(r"\s+(?:при |после |на высоте)", p, maxsplit=1)[0]
        if suffix.startswith(("вручную", "с помощью", "посредством")):
            p = re.split(r"\s+(?:вручную|с помощью|посредством|башенным краном)", p, maxsplit=1)[0]
        return p + " " + suffix
    action, _, _ = p.partition(" ")
    # A genitive object replaces the previous object, retaining only the action.
    return action + " " + suffix if action and suffix else p


def chain(doc: str, page: int, raw: Record) -> None | Record:
    steps = []
    current = raw
    for _ in range(100):
        proof = literal_proof(doc, page, current)
        if not proof:
            return None
        steps.append(proof)
        if not DITTO.match(proof["text"]):
            break
        prev = previous_raw(doc, page, current)
        if not prev:
            return None
        page, current = prev
    else:
        return None
    steps.reverse()
    return finish_chain(steps)


def finish_chain(steps: list[Record]) -> Record | None:
    if len(steps) < 2:
        return None
    anchor = steps[0]["text"]
    resolved = anchor
    tools = [m.group() for m in TOOL.finditer(name_form(anchor))]
    for step in steps[1:]:
        local = step["text"]
        resolved = resolve_ditto(resolved, local)
        local_tools = [m.group() for m in TOOL.finditer(name_form(local))]
        if re.search(r"вручную|вместо|без крана|другим краном", local, re.I):
            tools = local_tools
        elif local_tools:
            # Explicit new container replaces old container, not the crane.
            if any("кран" in x for x in local_tools):
                tools = [x for x in tools if "кран" not in x]
            if any("поддон" in x for x in local_tools):
                tools = [x for x in tools if "поддон" not in x]
            tools.extend(local_tools)
    canonical = work_parts(resolved, None, False, resolved)["canonical_name"]
    if TRANSPORT.match(canonical):
        canonical = METHOD.split(canonical, maxsplit=1)[0].strip()
    return dict(
        operation=resolved,
        canonical=canonical,
        chain=steps,
        inherited_tools=list(dict.fromkeys(tools)),
    )


def merged_cell(doc: str, page: int, raw: Record, column: str) -> Record | None:
    """Only a physically spanning cell can supply an absent heading.
    An empty cell on its own is never interpreted as an implicit repeat.
    """
    row_cells = [x for x in raw.get("cells", []) if x.get("bbox") and x.get("words")]
    if not row_cells or cell(raw, column):
        return None
    midpoint = sum((min(x["bbox"][1] for x in row_cells), max(x["bbox"][3] for x in row_cells))) / 2
    hits = []
    for r in layout.snapshot()["pages"].get(f"{doc}:{page}", {}).get("rows", []):
        if r["table_id"] != raw["table_id"] or r["kind"] != raw["kind"] or r["end"] > raw["start"]:
            continue
        for x in r["cells"]:
            if x["column"] == column and x.get("words") and x["bbox"][1] < midpoint < x["bbox"][3]:
                hits.append(literal_proof(doc, page, r, column))
    return hits[0] if len(hits) == 1 else None


def row_layout(doc: str, page: int, raw: Record, start: int, end: int) -> Record:
    from nir_project._engine.table_context import table_maps
    from nir_project._engine.table_frames import wrap

    complete = {}
    context = {}
    merged = {}
    for x in raw["cells"]:
        col = x["column"]
        p = literal_proof(doc, page, raw, col)
        if p:
            p["text"], p["word_wrap_edits"] = wrap(x)
            if start <= p["start"] < p["end"] <= end:
                complete[col] = p
            else:
                context[col] = p
        elif col in {"operation", "purpose", "parameter", "performers"}:
            parent = merged_cell(doc, page, raw, col)
            if parent:
                merged[col] = parent
    mapped = table_maps(doc).get((page, raw["start"]))
    header = None
    if mapped:
        header = {
            "page": mapped[3],
            "start": mapped[4]["start"],
            "end": mapped[4]["end"],
            "roles": mapped[1],
            "table_id": mapped[4]["table_id"],
        }
    return {"complete": complete, "context": context, "merged": merged, "header": header}


def enrich(row: Record, chunks: list[Record]) -> list[Record]:
    chunks = copy.deepcopy(chunks)
    loc = row.get("text_locator")
    if loc:
        doc, pg = loc["doc_id"], loc["page"]
        raws = layout.snapshot()["pages"].get(f"{doc}:{pg}", {}).get("rows", [])
        for c in chunks:
            d = c.get("content")
            if not isinstance(d, dict) or c.get("v195_norm"):
                continue
            matches = [
                r
                for r in raws
                if r.get("table_id") == c.get("table_id")
                and r["start"] <= loc["start"] + c["start"] < loc["start"] + c["end"] <= r["end"]
            ]
            if len(matches) != 1:
                continue
            raw = matches[0]
            c["v1912_row"] = dict(
                doc_id=doc,
                page=pg,
                start=raw["start"],
                end=raw["end"],
                table_id=raw["table_id"],
                row=ordinal(raw),
            )
            op = cell(raw, "operation")
            if DITTO.match(op):
                ctx = chain(doc, pg, raw)
                if ctx:
                    c["v1912_continuation"] = d["v1912_continuation"] = ctx
                    first = ctx["chain"][0]
                    c["prior_operation"] = {**first, "text": ctx["operation"]}
                    c["operation_parent"] = {**first, "operation": first["text"]}
                    d["prior_operation"] = ctx["operation"]
                    d["inherited_equipment"] = ctx["inherited_tools"]
            layout_evidence = row_layout(
                doc, pg, raw, loc["start"] + c["start"], loc["start"] + c["end"]
            )
            c["v1912_layout"] = layout_evidence
            d["v1912_header"] = layout_evidence["header"]
            d["v1912_merged"] = layout_evidence["merged"]
            # Repair existing physical role cells, never overwrite a v19.9
            # remapped field with a legacy column name from a collapsed grid.
            for col, p in layout_evidence["complete"].items():
                if (
                    col in d.get("cells", {})
                    and col not in d.get("incomplete_columns", [])
                    and p["word_wrap_edits"]
                ):
                    d["cells"][col] = p["text"]
            # Full multiline cells recovered only from the same PDF row.
            # Context outside target is marked as context, never a new assertion.
            d["v1912_row_context"] = {**layout_evidence["merged"], **layout_evidence["context"]}
            for column in ("operation", "parameter", "purpose", "method_and_tools", "performers"):
                proof = literal_proof(doc, pg, raw, column)
                if proof and column in d.get("incomplete_columns", []):
                    d["v1912_row_context"][column] = proof
            # Repeated headings are context only. Preserve distinct metric units.
            for key in ("unit", "resource_unit", "base_unit"):
                u = d.get("cells", {}).get(key)
                if isinstance(u, str) and "не подтверждена" not in u:
                    d["cells"][key] = normalize_unit(u)
    # Anaphoric prose links to an immediately preceding clause, not broad headings.
    for i, c in enumerate(chunks):
        if c["kind"] != "prose" or not ANAPHOR.match(c["quote"].strip()) or i == 0:
            continue
        p = chunks[i - 1]
        if p["kind"] != "prose":
            continue
        c["v1912_antecedent"] = p.get("v1912_antecedent") or dict(
            span=p["span"], quote=p["quote"], start=p["start"], end=p["end"]
        )
    return chunks


def continuation_support(e: Record, kind: str, c: Record) -> bool:
    ctx = c.get("v1912_continuation")
    if not ctx:
        return False
    name = e.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    if kind == "work":
        return match_words(name, ctx["canonical"]) or name_form(name) == name_form(ctx["canonical"])
    if kind == "equipment":
        return any(match_words(name, t) for t in ctx["inherited_tools"])
    return False


def continuation_guard(x: Record, c: Record) -> Record:
    ctx = c.get("v1912_continuation")
    if not ctx:
        raise ValueError("unresolved continuation operation")
    if not continuation_support({"name": x["work"]}, "work", c):
        raise ValueError("continuation must identify current operation")
    if TRANSPORT.match(ctx["canonical"]) and x["type"] == "material":
        raise ValueError("transport cargo is not consumed material")
    # Row attributes are validated individually by the existing evidence validator.
    return x
