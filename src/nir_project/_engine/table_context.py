"""Recover roles only from actual column headers and matching PDF geometry."""

from __future__ import annotations

import re
from collections import Counter
from functools import cache
from typing import Any

from nir_project._engine.norm_geometry import proof
from nir_project.core import pdf_layout as l
from nir_project.data_io import Record


def plain(s: str) -> str:
    return l.clean(re.sub(r"(?<=[а-яё])-\s+(?=[а-яё])", "", s, flags=re.I)).casefold()


def header_roles(cells: list[Record]) -> tuple[str, dict[Any, str]] | None:
    roles: dict[str, str] = {}
    for c in cells:
        t = plain(l.words_value(c["words"]))
        if re.search(r"п/п|^№", t):
            role = "row"
        elif "контролируемые операции" in t:
            role = "parameter"
        elif "подлежащих контролю" in t:
            role = "operation"
        elif "предмет контроля" in t:
            role = "parameter"
        elif re.search("способ[ы]? (?:и средства )?контроля", t):
            role = "method_and_tools"
        elif "время проведения контроля" in t:
            role = "period"
        elif "кто и когда" in t or "за контроль" in t:
            role = "performers"
        elif "привлекается к контролю" in t:
            role = "additional_performers"
        elif "допуски" in t or "оценки качества" in t:
            role = "tolerance"
        elif re.search(r"наименование.*(?:машин|оборудования|инструмент|оснастки)", t):
            role = "equipment"
        elif re.search(r"марка|модель|тип", t):
            role = "model"
        elif "характеристик" in t:
            role = "characteristics"
        elif "назначение" in t:
            role = "purpose"
        elif "количество" in t:
            role = "quantity"
        elif "наименование работ" in t:
            role = "operation"
        elif re.search(r"ед\.?\s*изм|единиц\w* измерения", t):
            role = "unit"
        elif "объем работ" in t or "объём работ" in t:
            role = "work_quantity"
        else:
            return None
        if role in roles.values():
            return None
        roles[c["column"]] = role
    vals = set(roles.values())
    kind = (
        "quality_control"
        if {"parameter", "method_and_tools", "performers"} <= vals
        else "equipment"
        if {"equipment", "quantity"} <= vals
        else "work_volume"
        if {"operation", "unit", "work_quantity"} <= vals
        else None
    )
    if not kind:
        return None
    return kind, roles


def aligned(c: Record, h: Record) -> bool:
    return bool(abs(c["bbox"][0] - h["bbox"][0]) < 2 and abs(c["bbox"][2] - h["bbox"][2]) < 2)


@cache
def table_maps(
    doc: str,
) -> dict[
    tuple[int, int], tuple[str, dict[str, str], tuple[str, Record] | int | None, int, Record]
]:
    output: dict[
        tuple[int, int], tuple[str, dict[str, str], tuple[str, Record] | int | None, int, Record]
    ] = {}
    prior: (
        tuple[str, int, Record, str | None, dict[str, str], int, tuple[str, Record] | int | None]
        | None
    ) = None
    for ident, p in sorted(
        l.snapshot()["pages"].items(), key=lambda x: int(x[0].rsplit(":", 1)[1])
    ):
        d, pg = ident.rsplit(":", 1)
        pg = int(pg)
        if d != doc:
            continue
        last: (
            tuple[
                str, int, Record, str | None, dict[str, str], int, tuple[str, Record] | int | None
            ]
            | None
        ) = None
        for r in p["rows"]:
            # Allow immediately adjacent continuation only, with unchanged columns.
            inherited = (
                last
                if last and last[0] == r["table_id"]
                else prior
                if last is None and prior and prior[1] == pg - 1
                else None
            )
            h = header_roles(r["cells"])
            # A previously typed numeric header establishes the ordered grid
            # even if the preceding textual header is split across pages.
            vals = [l.words_value(c["words"]) for c in r["cells"]]
            typed = {c["column"] for c in r["cells"]}
            required = {"row", "equipment", "model", "characteristics", "purpose", "quantity"}
            if (
                r["kind"] == "equipment"
                and required <= typed
                and vals == [str(i + 1) for i in range(len(vals))]
            ):
                h = ("equipment", {c["column"]: c["column"] for c in r["cells"]})
            if h:
                kind, roles = h
                last = (r["table_id"], pg, r, kind, roles, pg, None)
                output[(pg, r["start"])] = ("header", {}, None, pg, r)
                continue
            if inherited and inherited[3]:
                _, _, head, inherited_kind, roles, headpg, op = inherited
                assert inherited_kind is not None
                kind = inherited_kind
                geom = {}
                for c in r["cells"]:
                    matches = [x for x in head["cells"] if aligned(c, x)]
                    if len(matches) == 1:
                        geom[c["column"]] = roles[matches[0]["column"]]
                if (
                    len(geom) == len(r["cells"])
                    and len(set(geom.values())) == len(geom)
                    and len(geom) >= 2
                ):
                    if kind == "equipment":
                        row_cell = next((x for x in r["cells"] if geom[x["column"]] == "row"), None)
                        row_number = l.words_value(row_cell["words"]) if row_cell else ""
                        if (
                            not row_number.isdigit()
                            or isinstance(op, int)
                            and int(row_number) != op + 1
                        ):
                            last = (r["table_id"], pg, r, None, {}, pg, None)
                            continue
                        op = int(row_number)
                    operation = next(
                        (x for x in r["cells"] if geom[x["column"]] == "operation"), None
                    )
                    if operation and re.search(
                        r"[а-яё]{3}", l.words_value(operation["words"]), re.I
                    ):
                        ws = operation["words"]
                        op = (
                            l.words_value(ws),
                            proof(doc, pg, min(w["start"] for w in ws), max(w["end"] for w in ws)),
                        )
                    output[(pg, r["start"])] = (kind, geom, op, headpg, head)
                    last = (r["table_id"], pg, head, kind, roles, headpg, op)
                    continue
                # A collapsed single cell can still carry individually
                # positioned PDF words. A lone continuation cell does not
                # constitute a new relation nor break the immediately
                # preceding verified grid.
                if kind == "equipment" and len(r["cells"]) == 1:
                    merged = r["cells"][0]
                    if len(geom) == 1:
                        last = (r["table_id"], pg, head, kind, roles, headpg, op)
                        continue
                    if (
                        abs(merged["bbox"][0] - head["cells"][0]["bbox"][0]) < 2
                        and abs(merged["bbox"][2] - head["cells"][-1]["bbox"][2]) < 2
                    ):
                        first = merged["words"][0]["text"] if merged["words"] else ""
                        if not first.isdigit() or not isinstance(op, int) or int(first) != op + 1:
                            last = (r["table_id"], pg, r, None, {}, pg, None)
                            continue
                        op = int(first)
                        output[(pg, r["start"])] = (kind, {}, op, headpg, head)
                        last = (r["table_id"], pg, head, kind, roles, headpg, op)
                        continue
            last = (r["table_id"], pg, r, None, {}, pg, None)
            # Not eligible for propagation.
            last = None if not p["rows"] else last
        prior = last if last and last[3] else None
    return output


@cache
def corpus_words() -> Counter[Any]:
    from collections import Counter

    return Counter(
        x.casefold().replace("ё", "е")
        for t in l.pages().values()
        for x in re.findall(r"[а-яё]+", t, re.I)
    )


def join_wrapped_words(cell: Record) -> tuple[str, list[Record]]:
    freq = corpus_words()
    words = cell["words"]
    out = []
    edits = []
    i = 0
    while i < len(words):
        a = words[i]
        token = a["text"]
        if i + 1 < len(words):
            b = words[i + 1]
            tail = b["text"]
            merged = (token + tail).casefold().replace("ё", "е")
            wrap = b["bbox"][1] > a["bbox"][1] + 3 and abs(b["bbox"][0] - cell["bbox"][0]) < 8
            if (
                wrap
                and re.fullmatch(r"[а-яё]+", token + tail, re.I)
                and freq[merged] >= 2
                and min(
                    freq[token.casefold().replace("ё", "е")],
                    freq[tail.casefold().replace("ё", "е")],
                )
                <= 1
            ):
                out.append(token + tail)
                edits.append(
                    {
                        "start": a["start"],
                        "end": b["end"],
                        "from": token + " " + tail,
                        "to": token + tail,
                    }
                )
                i += 2
                continue
        out.append(token)
        i += 1
    return " ".join(out), edits


def split_grid_words(
    raw: Record, header: Record, a: int, b: int
) -> tuple[Record, list[str], list[Record]] | None:
    # Assign only visible words from this row to exactly one physical column.
    # Footnote content is excluded at its source delimiter. Missing/clipped
    # quantity is not inherited.
    groups: dict[str, list[Record]] = {}
    all_words = raw["cells"][0]["words"]
    for w in all_words:
        if re.fullmatch(r"_{3,}", w["text"]):
            break
        x = (w["bbox"][0] + w["bbox"][2]) / 2
        cols = [c for c in header["cells"] if c["bbox"][0] <= x < c["bbox"][2]]
        if len(cols) != 1:
            return None
        col = cols[0]["column"]
        groups.setdefault(col, []).append(w)
    values = {}
    missing = []
    evidence = []
    for col, ws in groups.items():
        local = [w for w in ws if a <= w["start"] < w["end"] <= b]
        if len(local) != len(ws):
            missing.append(col)
        if not local:
            continue
        val = l.words_value(local)
        if col in {"row", "quantity"} and (col in missing or not re.fullmatch(r"[1-9]\d*", val)):
            continue
        values[col] = val
        evidence.append(
            {
                "column": col,
                "start": min(w["start"] for w in local),
                "end": max(w["end"] for w in local),
                "value": val,
            }
        )
    if not values.get("equipment") or not values.get("row") or not values.get("quantity"):
        return None
    return values, missing, evidence


def recover(row: Record, chunks: list[Record]) -> list[Record]:
    loc = row.get("text_locator")
    if not loc:
        return chunks
    doc, pg = loc["doc_id"], loc["page"]
    source = l.snapshot()["pages"].get(f"{doc}:{pg}", {}).get("rows", [])
    maps = table_maps(doc)
    for c in chunks:
        if not isinstance(c.get("content"), dict) or not c["content"].get("cells"):
            continue
        raw = [
            r
            for r in source
            if r["start"] <= loc["start"] + c["start"] < loc["start"] + c["end"] <= r["end"]
            and r["table_id"] == c.get("table_id")
        ]
        if len(raw) != 1:
            continue
        if (
            c["kind"] == "gesn_norm"
            and not raw[0].get("norm_headers")
            and all(
                re.fullmatch(r"\d{3}-\d{2}", l.words_value(cell["words"]))
                for cell in raw[0]["cells"]
            )
        ):
            c["kind"] = "non_assertion"
            continue
        for cell in raw[0]["cells"]:
            col = cell["column"]
            if col not in {
                "operation",
                "equipment",
                "resource_name",
                "method_and_tools",
                "parameter",
            } or col in c["content"].get("incomplete_columns", []):
                continue
            if c["content"]["cells"].get(col) != l.words_value(cell["words"]):
                continue
            joined, edits = join_wrapped_words(cell)
            if edits:
                c["content"]["cells"][col] = joined
                c["content"].setdefault("word_wrap_repairs", []).extend(edits)
        if c["kind"] != "unclassified":
            continue
        found = maps.get((pg, raw[0]["start"]))
        if not found:
            continue
        kind, geom, op, headpg, head = found
        if kind == "header":
            c["kind"] = "non_assertion"
            continue
        d = c["content"]
        if not geom:
            restored = split_grid_words(
                raw[0], head, loc["start"] + c["start"], loc["start"] + c["end"]
            )
            if not restored:
                continue
            d["cells"], d["incomplete_columns"], c["pdf_cells"] = restored
            c["kind"] = d["kind"] = kind
            d["header_evidence"] = proof(doc, headpg, head["start"], head["end"])
            continue
        d["cells"] = {geom[k]: v for k, v in d["cells"].items() if k in geom}
        d["incomplete_columns"] = [geom.get(k, k) for k in d.get("incomplete_columns", [])]
        for e in c.get("pdf_cells", []):
            e["column"] = geom.get(e["column"], e["column"])
        c["kind"] = d["kind"] = kind
        d["header_evidence"] = proof(doc, headpg, head["start"], head["end"])
        if kind == "quality_control":
            if isinstance(op, tuple) and not d["cells"].get("operation"):
                d["cells"]["operation"] = op[0]
                d["operation_context"] = op[1]
            # In a merged "who and when" cell, only explicit period is split.
            m = re.search(
                r"\b(?:в процессе|по окончани[ию]|после|до начала)\b.*",
                d["cells"].get("performers", ""),
                re.I,
            )
            if m and "performers" not in d["incomplete_columns"]:
                d["cells"]["period"] = m[0].strip(" .")
                d["cells"]["performers"] = d["cells"]["performers"][: m.start()].strip(" ,;.")
    return chunks
