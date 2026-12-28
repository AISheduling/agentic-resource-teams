"""Evidence-based row ownership, continuation provenance and role-specific links."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable

from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.relation_quality import (
    clean_source,
    relation_signature,
    rename_work,
    row_operation,
)
from nir_project.core.compact import convert
from nir_project.core.grounding import match_words
from nir_project.core.pdf_layout import segments, snapshot, words_value
from nir_project.core.schema import validate
from nir_project.core.table_roles import row_uid
from nir_project.data_io import Record, prediction_record


def verified_parent(row: Record, c: Record) -> None | Record:
    prior = c.get("prior_operation") or {}
    loc = row.get("text_locator") or {}
    if not prior or prior.get("page") != loc.get("page") or not c.get("table_id"):
        return None
    table = snapshot()["pages"].get(f"{loc['doc_id']}:{loc['page']}", {}).get("rows", [])
    pos = loc["start"] + c["start"]
    for parent in reversed(table):
        if parent["end"] > pos:
            continue
        if parent.get("table_id") != c["table_id"] or parent["kind"] != c["kind"]:
            return None
        cells = [x for x in parent["cells"] if x["column"] == "operation" and x["words"]]
        if len(cells) != 1:
            return None
        words = cells[0]["words"]
        text = words_value(words)
        if re.match(r"^то же\b", text, re.I):
            continue
        if min(w["start"] for w in words) != prior["start"] or text != prior["text"]:
            return None
        return dict(
            table_id=c["table_id"],
            page=loc["page"],
            start=prior["start"],
            end=prior["end"],
            operation=text,
        )
    return None


def scoped_segments(row: Record) -> list[Record]:
    result = segments(row)
    for c in result:
        if c["kind"] not in ("labor_norm", "work_volume", "labor_graph") or not re.match(
            r"^то же\b", c["content"]["cells"].get("operation", ""), re.I
        ):
            continue
        parent = verified_parent(row, c)
        if parent:
            c["operation_parent"] = parent
            c["content"]["operation_parent"] = {k: parent[k] for k in ("page", "start", "end")}
            # Model sees the local cargo and a separately scoped operation anchor.
            c["content"]["inherited_equipment"] = inherited_tools(c)
        else:
            c["prior_operation"] = None
            c["content"].pop("prior_operation", None)
    return result


def inherited_tools(c: Record) -> list[str]:
    parent = c.get("operation_parent")
    if not parent:
        return []
    op = clean_source(parent["operation"])
    local = clean_source(c["content"]["cells"].get("operation", ""))
    if not op.startswith("подача ") or not re.match(r"^то же\s+[^\d ]", local):
        return []
    if re.search(r"вручную|другим|другой|вместо|без крана", local):
        return []
    tools = []
    if re.search(r"башенн\w*\s+кран\w*", op):
        tools.append("башенный кран")
    # Pallet must occur locally: the prior container may be changed.
    if re.search(r"поддон\w*", local):
        tools.append("поддон")
    return tools


def continuation_name(c: Record) -> str | None:
    if not c.get("operation_parent"):
        return None
    local = clean_source(c["content"]["cells"].get("operation", ""))
    parent = clean_source(c["operation_parent"]["operation"])
    if not parent.startswith("подача ") or not local.startswith("то же "):
        return None
    cargo = re.split(
        r"\s+(?:до|по|при|на поддон\w*|башенн\w*\s+кран\w*|вручную)\b", local[6:], maxsplit=1
    )[0].strip(" ,.")
    return "подача " + cargo if re.search(r"[а-я]{3}", cargo) else None


def clear_catalog_choices(row: Record, result: Record) -> Record:
    """A choice of an equivalent model is not a choice of catalog rows."""
    if not result.get("alternative_expressions"):
        return result
    out = copy.deepcopy(result)
    chunks = scoped_segments(row)
    remaining = []
    audit = []
    for expr in out["alternative_expressions"]:
        group = expr.get("group")
        members = [
            r for r in out["relations"] if (r.get("alternative_logic") or {}).get("group") == group
        ]
        evidence = expr.get("evidence", "")
        covered = [c for c in chunks if c["quote"] in evidence and c["kind"] != "non_assertion"]
        tables = {c.get("table_id") for c in covered}
        choices = [c for c in covered if re.search(r"\b(?:или|либо)\b", c["quote"], re.I)]
        # Need positively identified catalog cells. Prose and explicit
        # multi-row alternatives must retain their complete expression.
        fake = bool(
            len(members) > 1
            and len(covered) > 1
            and len(tables) == 1
            and None not in tables
            and all(c["kind"] == "equipment" for c in covered)
            and all(any(r["quote"] == c["quote"] for c in covered) for r in members)
            and choices
            and all(
                re.fullmatch(
                    r"[\s\S]*?\bили\s+аналогичн\w*\s*\)?[ .]*",
                    c["content"]["cells"].get("model", ""),
                    re.I,
                )
                and len(re.findall(r"\b(?:или|либо)\b", c["quote"], re.I)) == 1
                for c in choices
            )
        )
        if fake:
            for r in members:
                r.pop("alternative_logic", None)
            audit.append(
                dict(
                    action="catalog_equivalent_model_not_resource_alternative",
                    group=group,
                    evidence=evidence,
                )
            )
        else:
            remaining.append(expr)
    out["alternative_expressions"] = remaining
    if audit:
        out["catalog_scope_audit"] = audit
    return out


def operation_name(op: str) -> str:
    op = op.strip(" .")
    op = re.sub(
        r"^укладка (?:отдельных )?арматурных стержней в перемычки (оконных|дверных) проемов\b",
        lambda m: (
            "укладка арматурных стержней в "
            + ("оконные" if m[1] == "оконных" else "дверные")
            + " перемычки"
        ),
        op,
    )
    m = re.fullmatch(r"раскладка (.+?), подача и разравнивание раствора для кладки (.+)", op)
    if m and re.search(r"кирпича|камня", m[1]):
        obj = "кирпича" if "кирпича" in m[1] else "камня"
        return "подача " + obj + " и раствора для кладки " + m[2]
    return re.sub(r'["«»]', "", op)


def normalize(r: Record, c: Record, main: str) -> None:
    s = r["resource"]
    w = r["work"]
    q = clean_source(c["quote"])
    name = s["name"]
    if c["kind"] in ("labor_graph", "labor_norm"):
        if c.get("operation_parent"):
            r["operation_parent"] = c["operation_parent"]
        if row_operation(c) and (
            s["type"] in ("norm", "labor")
            or "стержней" in w["name"]
            or w["name"].startswith("подача ")
        ):
            rename_work(r, operation_name(w["name"]))
    if c["kind"] in ("labor_norm", "work_volume") and c.get("operation_parent"):
        new_work = continuation_name(c)
        # Only rewrite transport operations; never relabel independent work.
        if (
            new_work
            and w["name"].startswith("подача ")
            and (name in inherited_tools(c) or s["type"] == "norm" or match_words(name, c["quote"]))
        ):
            rename_work(r, new_work)
            r["operation_parent"] = c["operation_parent"]
    if c["kind"] == "prose":
        # In a compound construction title a trailing instrument belongs to
        # the explicitly named lifting/installation action, not each masonry action.
        m = re.search(
            "(?:с монтажом|с установкой)\\s+(перемычек(?:\\s+над\\s+[^,.;]+?\\s+проемами)?)"
            "\\s+башенным краном",
            q,
        )
        if (
            m
            and s["type"] == "equipment"
            and name == "башенный кран"
            and re.search(r"кладк|монтаж|установ", w["name"])
        ):
            rename_work(r, "монтаж " + m[1])
        if (
            re.search(r"при кладке забутки|укладк\w* кирпичей в забутку", q)
            and not re.search(r"подач|контрол|провер|внутренн\w+ верст", w["name"])
            and re.search("кладк|забутк", w["name"])
        ):
            rename_work(r, "кладка забутки")
        if (
            main
            and main.startswith("кладка ")
            and w["name"] in ("кладка кирпичной стены", "кирпичная кладка стен")
            and "стен" in main
        ):
            rename_work(r, main)
        if name == "ящик" and re.search(r"ящик\w* (?:с раствором|для раствора)", q):
            name = "ящик для раствора"
        if name == "кирпичи":
            name = "кирпич"
    if (
        name == "раствор"
        and s["type"] == "material"
        and re.match(r"^(?:кирпичная )?кладка\b", w["name"])
        and "раствор" in q
        and not re.search("цементн|известков|добавк|гипсов|марки|марка|противомороз", q)
    ):
        name = "кладочный раствор"
    if name == "поддоны" and s["type"] == "equipment":
        name = "поддон"
    if c["kind"] == "equipment":
        # Preserve actual equipment model code while keeping the specification
        # and manufacturer already present in their own metadata fields.
        model = c["content"]["cells"].get("model", "")
        if "model" not in c["content"].get("incomplete_columns", []):
            m = re.search(r"\bпроект\s+(?:N|№)\s*([А-ЯA-Z][0-9]+[А-ЯA-Z0-9-]*)\b", model, re.I)
            if m and m[1].casefold() not in name.casefold():
                name += " " + m[1]
        name = re.sub(r"\s+(?:емк\.\s*\d+(?:[.,]\d+)?\s*м[23]?|\d+-х метровое)$", "", name)
        name = re.sub("^каски строительные$", "каска строительная", name)
    if c["kind"] == "materials":
        name = re.sub("^керамический камень ", "камень керамический ", name).replace('"', "")
    if name != s["name"]:
        s.setdefault("source_label", s["name"])
        s["name"] = s["canonical_name"] = name


def derived(c: Record, main: str) -> Iterable[tuple[str, str, str]]:
    q = clean_source(c["quote"])
    if re.search(r"запрещ|не допуска|вместо|не применяется|не применять|\bлибо\b|\bили\b", q):
        return
    if c["kind"] == "labor_graph" and main:
        cells = c["content"]["cells"]
        if "operation" in c["content"].get("incomplete_columns", []):
            return
        op = clean_source(cells.get("operation", ""))
        if "для кладки" in op and "раскладк" in op:
            work = "кладка забутки" if "для кладки забутки" in op else main
            for pattern, name in [
                (r"пустотелого керамического камня", "пустотелый керамический камень"),
                (r"облицовочного кирпича", "облицовочный кирпич"),
                (r"раскладка кирпича", "кирпич"),
                (r"раскладка камней", "камень"),
                (r"раствора", "кладочный раствор"),
            ]:
                if re.search(pattern, op):
                    yield work, name, "material"
        if "установка порядовок" in op:
            yield main, "порядовка", "equipment"
        if "натягивание причального шнура" in op:
            yield main, "причальный шнур", "equipment"
        if "укладка металлической сетки" in op:
            yield main, "металлическая сетка", "material"
        if "выверка кладки по отвесу" in op:
            yield "выверка кладки", "отвес", "equipment"
    if c["kind"] in ("labor_norm", "work_volume"):
        new_work = continuation_name(c)
        if new_work:
            for name in inherited_tools(c):
                yield new_work, name, "equipment"
    if (
        c["kind"] == "prose"
        and main
        and main.startswith("кладка ")
        and "условные обозначения:" in q
    ):
        for part in q.split(";"):
            if not re.search(r"\d+\s*-\s*", part):
                continue
            for marker, name, kind in [
                ("поддон с", "поддон", "equipment"),
                ("ящик с раствором", "ящик для раствора", "equipment"),
                ("ящик с раствором", "кладочный раствор", "material"),
                ("облицовочным кирпичом", "облицовочный кирпич", "material"),
                ("керамическим пустотелым камнем", "керамический пустотелый камень", "material"),
                (
                    "керамическим кирпичом для забутки",
                    "керамический кирпич для забутки",
                    "material",
                ),
                ("арматурные сетки", "арматурная сетка", "material"),
                ("ограждение подмостей", "ограждение подмостей", "equipment"),
            ]:
                if marker in part:
                    yield main, name, kind


def refine(v: RuntimeNamespace, row: Record, result: Record, method: str = "B0") -> Record:
    result = clear_catalog_choices(row, result)
    if result.get("alternative_expressions") or result.get("error"):
        return result
    out = copy.deepcopy(result)
    main = v.main_context(row)
    chunks = scoped_segments(row)
    byquote: dict[str, list[Record]] = {}
    for c in chunks:
        byquote.setdefault(c["quote"], []).append(c)
    kept = []
    audit = []
    seen = set()
    for r in out["relations"]:
        cs = byquote.get(r["quote"], [])
        if len(cs) != 1 or r.get("variant_id") or r.get("alternative_logic"):
            kept.append(r)
            continue
        c = cs[0]
        before = copy.deepcopy(r)
        try:
            normalize(r, c, main)
            validate([r], row["text"])
        except (ValueError, TypeError, KeyError):
            r = before
        if c["kind"] in ("labor_norm", "work_volume") and c.get("operation_parent"):
            new_work = continuation_name(c)
            # A resource found only in the parent cargo is not evidence in this row.
            if (
                new_work
                and r["resource"]["type"] == "material"
                and not match_words(r["resource"]["name"], c["quote"])
                and match_words(r["resource"]["name"], c["operation_parent"]["operation"])
            ):
                audit.append(dict(action="excluded_inherited_cargo", relation=r))
                continue
        if r != before:
            audit.append(dict(action="scope", before=before, after=r))
        sig = relation_signature(r)
        if sig in seen:
            audit.append(dict(action="duplicate", old=r))
            continue
        seen.add(sig)
        kept.append(r)
    for c in chunks:
        if len(byquote[c["quote"]]) != 1:
            continue
        for work, name, kind in derived(c, main):
            if any(r["quote"] == c["quote"] and r["resource"]["name"] == name for r in kept):
                continue
            try:
                # Table continuation must use the full parser, so current-row
                # values/units and the verified parent are checked as usual.
                if c["kind"] in ("labor_norm", "work_volume"):
                    import json

                    parsed = v.parse(
                        row,
                        dict(
                            raw=json.dumps(
                                {"items": [dict(work=work, name=name, type=kind, span=c["span"])]},
                                ensure_ascii=False,
                            ),
                            finish_reason="stop",
                        ),
                        method,
                    )
                    if len(parsed["relations"]) != 1:
                        continue
                    r = parsed["relations"][0]
                    r["operation_parent"] = c.get("operation_parent")
                else:
                    r = convert(dict(work=work, name=name, type=kind, quote=c["quote"]), row, [])
                prediction_record(row, [r])
                validate([r], row["text"])
            except (ValueError, TypeError, KeyError):
                audit.append(dict(action="rejected_derived", work=work, name=name, span=c["span"]))
                continue
            if c.get("table_id"):
                r["table_row_uid"] = row_uid(row, c)
            r["origin"] = "explicit_source_role"
            kept.append(r)
            audit.append(dict(action="explicit_source_role", relation=r))
    try:
        validate(kept, row["text"])
    except (ValueError, TypeError, KeyError):
        out["scope_audit"] = [dict(action="rollback_invalid_relations")]
        return out
    if bool(kept) != bool(out["relations"]):
        out["prior_semantic_status"] = out.get("status")
        out["status"] = out["semantic_status"] = "partial"
        out["valid_empty"] = False
    out["relations"] = kept
    out["scope_audit"] = audit
    out["table_rows"] = [
        dict(
            row_uid=row_uid(row, c),
            table_id=c["table_id"],
            span=c["span"],
            cells=c["content"]["cells"],
            incomplete_columns=c["content"].get("incomplete_columns", []),
            operation_parent=c.get("operation_parent"),
        )
        for c in chunks
        if c.get("table_id") and c["kind"] != "non_assertion"
    ]
    out.setdefault("stage_predictions", {})["scope_final"] = copy.deepcopy(kept)
    return out
