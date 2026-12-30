"""Conservative local lexical relations for previously unsupported role rows."""

from __future__ import annotations

import re

from nir_project._engine.norm_details import split_work
from nir_project._engine.norm_geometry import NEG
from nir_project._engine.operation_frames import edge
from nir_project._engine.source_geometry import norm_number
from nir_project.baseline.local_nlp import EQUIPMENT, LABOR, lex_matches
from nir_project.core import pdf_layout as layout
from nir_project.core.normalization import normalize_unit
from nir_project.data_io import Record


def quality_work(row: Record, c: Record) -> str | None:
    cells = c["content"]["cells"]
    missing = c["content"].get("incomplete_columns", [])
    if not cells.get("parameter") or "parameter" in missing:
        return None
    local = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", cells["parameter"]).strip(" .").lower()
    # The explicitly controlled parameter is the actual work, not the
    # parent production operation from a merged table cell.
    if local.startswith("контроль "):
        return local
    local = re.sub(
        r"^(отклонение|смещение|измерение|состояние|положение|расстояние)\b",
        lambda m: m[1][:-1] + "я",
        local,
    )
    local = re.sub(r"^отметки\b", "отметок", local)
    return "контроль " + local


def quality_edges(row: Record, c: Record) -> list[Record]:
    name = quality_work(row, c)
    if not name or NEG.search(c["quote"]):
        return []
    d = c["content"]["cells"]
    missing = c["content"].get("incomplete_columns", [])
    res = []
    patterns = EQUIPMENT + (
        ("рейка", r"рейк[аеиуой]+"),
        ("стальной метр", r"стальн\w*\s+метр\w*"),
        ("метр", r"(?<!\d\s)\bметр(?:ом|а)?\b"),
    )
    for kind, col, lex in (
        ("equipment", "method_and_tools", patterns),
        ("labor", "performers", LABOR + (("геодезист", r"геодезист\w*"),)),
    ):
        if col in missing or not d.get(col):
            continue
        for label, m in lex_matches(d[col], lex):
            x = edge(
                name,
                label,
                kind,
                c["quote"],
                cond=d.get("period") if "period" not in missing else None,
                mention=m[0],
            )
            x["v198_control_parameter"] = d["parameter"]
            res.append(x)
    return res


def norm_edges(c: Record) -> list[Record]:
    if c["kind"] != "labor_norm":
        return []
    d = c["content"]["cells"]
    missing = c["content"].get("incomplete_columns", [])
    if not d.get("operation") or "operation" in missing or "labor_cost_person_hour" in missing:
        return []
    q = norm_number(str(d.get("labor_cost_person_hour", "")).replace(" ", ""))
    if q is None:
        return []
    name, attrs, cond = split_work(d["operation"])
    if not re.search(r"[а-яё]{3}", name, re.I):
        return []
    x = edge(name.lower(), "затраты труда", "norm", c["quote"], cond=cond)
    x["work"]["attributes"] = attrs
    x["resource"].update(quantity=q, unit="чел.-ч")
    if "work_quantity" not in missing:
        x["work"]["quantity"] = norm_number(str(d.get("work_quantity", "")).replace(" ", ""))
    if "unit" not in missing and "unit:degree_unknown" not in missing and d.get("unit"):
        x["work"]["unit"] = normalize_unit(d["unit"])
    return [x]


def occupational_context(row: Record, c: Record) -> None | Record:
    loc = row.get("text_locator")
    if not loc or c["kind"] != "prose":
        return None
    page = layout.pages().get((loc["doc_id"], loc["page"]), "")
    pos = loc["start"] + c["start"]
    labels = list(
        re.finditer(
            r"Трудовые действия|Необходимые умения|Необходимые знания|Другие характеристики",
            page[:pos],
            re.I,
        )
    )
    ctx = row.get("context") or ""
    if not re.search(r"Трудовая функция", ctx, re.I):
        return None
    ctx_labels = list(
        re.finditer(
            r"Трудовые действия|Необходимые умения|Необходимые знания|Другие характеристики",
            ctx,
            re.I,
        )
    )
    heading = labels[-1][0] if labels else ctx_labels[-1][0] if ctx_labels else None
    if not heading or heading.lower() != "трудовые действия":
        return None
    if not labels and not (ctx_labels and row.get("context_locators")):
        return None
    # Direct profession + grade declaration. A qualification level is not a grade.
    grades = {
        (m[1].lower(), int(m[2]))
        for m in re.finditer(r"\b([А-ЯЁа-яё-]+)\s+(\d+)(?:-го|-й)?\s+разряд[а-яё]*", ctx, re.I)
    }
    if len(grades) != 1:
        return None
    profession, grade = next(iter(grades))
    if not any(n == profession for n, _ in LABOR):
        return None
    return {"profession": profession, "grade": grade, "section": "Трудовые действия"}


def occupational_edges(row: Record, c: Record) -> list[Record]:
    scope = occupational_context(row, c)
    if not scope:
        return []
    q = c["quote"]
    if NEG.search(q) or re.search(r"Необходимые умения|Необходимые знания", q, re.I):
        return []
    # Each complete action is a direct responsibility of the explicitly graded profession.
    # Keep tool/material patient semantics separate.
    m = re.match(
        r"^([А-ЯЁа-яё][^.;:]{3,110}?)\s+(?:с помощью|при помощи|посредством)\s+([^.;:]+)", q, re.I
    )
    raw = m[1] if m else q
    name, attrs, cond = split_work(raw)
    if not re.match(
        r"^(?:ремонт|монтаж|демонтаж|контроль|[А-ЯЁа-яё]+(?:ка|ние|ция|чение|тие|ление))\b",
        name,
        re.I,
    ):
        return []
    r = edge(name.lower(), scope["profession"], "labor", q, grade=scope["grade"], cond=cond)
    r["work"]["attributes"] = attrs
    r["v198_profession_context"] = scope
    out = [r]
    if m:
        for tool, mat in lex_matches(m[2], EQUIPMENT):
            r = edge(name.lower(), tool, "equipment", q, cond=cond, mention=mat[0])
            r["work"]["attributes"] = attrs
            out.append(r)
    return out
