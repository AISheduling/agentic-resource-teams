"""Conservative source-based graph semantics; no gold data in extraction."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.core.canonical_naming import resource_parts as base_resource_parts
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.data_io import Record
from nir_project.evaluation.metrics import key

CONTROL = re.compile(r"\b(?:след(?:ит|ят)\s+за|провер\w*|контрол\w*|измер\w*|вывер\w*)\b", re.I)
CONTROL_OBJECT = re.compile(
    r"лицев\w*\s+поверхност|рисунк\w*\s+перевязк|горизонтальност|вертикальност|"
    r"качеств\w*\s+(?:кирпич|кладк)|цвет\w*|оттен\w*|закладк\w*\s+углов",
    re.I,
)
CONSTRUCTION = re.compile(
    r"\b(?:укладыва(?:ет|ют|ть)|устанавлива(?:ет|ют|ть)|монтиру(?:ет|ют|ется)|"
    r"расстила(?:ет|ют|ть)|разравнива(?:ет|ют|ть)|клад(?:ут|ет|ёт)|"
    r"осажива(?:ет|ют|ть)|заполня(?:ет|ют|ть)|пода(?:ет|ёт|ют|ча))\b",
    re.I,
)
TECHNIQUE = re.compile(
    r"^(?:подгребани|разравнивани|расстилани|раскладывани|осаживани|"
    r"прижимани|подрезани|укладывани)\w*\b",
    re.I,
)
MASONRY_CONTEXT = re.compile(r"\b(?:при\s+кладке|в процессе\s+кладки)\b", re.I)


def control_only(text: str) -> bool:
    """A positive quality-control assertion without a competing execution action."""
    return bool(
        CONTROL.search(text) and CONTROL_OBJECT.search(text) and not CONSTRUCTION.search(text)
    )


def material_control_object(resource: str, text: str) -> bool:
    # Restrict exclusion to explicit control object and no competing consumption.
    if not control_only(text):
        return False
    for match in re.finditer(
        r"(?:качеств\w*|цвет\w*|оттен\w*|состояни\w*)\s+(?:\w+\s+)?([а-яё-]+)",
        text,
        re.I,
    ):
        if match_words(resource, match.group()):
            return True
    return False


def hierarchical_action(name: str, main: str | None, text: str) -> bool:
    title = name_form(main or "")
    local = name_form(text)
    if ("наружн" in title and "внутренн" in local and "наружн" not in local) or (
        "внутренн" in title and "наружн" in local and "внутренн" not in local
    ):
        return False
    return bool(
        main
        and name_form(main).startswith("кладка ")
        and TECHNIQUE.match(name_form(name))
        and MASONRY_CONTEXT.search(text)
        and match_words(name, text)
    )


# Exclusive transport means are evidenced by a local instrumental construction;
# a receiver/container may legitimately belong to several operations.
TRANSPORT_ACTION = re.compile(
    r"\b(?:подач[аеиу]|перегрузк[аеиу]|доставк[аеиу]|перемещени[еяию])\b", re.I
)
EXPLICIT_MEANS = re.compile(
    r"\b(?:через|с помощью|посредством)\s+([^,;.]+)|\b([а-яё-]+(?:\s+[а-яё-]+)?\s+краном)\b", re.I
)


def transport_scope(work: str, resource: str, quote: str) -> set[str]:
    """Return supported operation scopes for an explicit transport instrument."""
    anchors = list(TRANSPORT_ACTION.finditer(quote))
    if len(anchors) < 2:
        return set()
    scopes = set()
    for i, anchor in enumerate(anchors):
        end = anchors[i + 1].start() if i + 1 < len(anchors) else len(quote)
        clause = quote[anchor.end() : end]
        # Only local explicit means; do not treat container mentions as exclusive.
        for means in EXPLICIT_MEANS.finditer(clause):
            mention = means.group(1) or means.group(2)
            if match_words(resource, mention):
                scopes.add(name_form(anchor.group())[:5])
    return scopes


def transport_mismatch(work: str, resource: str, quote: str) -> bool:
    scopes = transport_scope(work, resource, quote)
    action = TRANSPORT_ACTION.match(name_form(work))
    return bool(action and scopes and action.group()[:5] not in scopes)


def install(
    v: RuntimeNamespace,
    p: RuntimeNamespace,
    runner: RuntimeNamespace,
) -> None:
    old_work, old_res, old_excluded, old_resource_name = (
        v.work_parts,
        v.resource_parts,
        v.excluded_role,
        v.resource_name,
    )
    old_parse: Callable[..., Record] = v.parse
    old_comparison: Callable[[Path, list[Record]], Record] = p.comparison

    def work_parts(
        name: str, main: str | None = None, prose: bool = True, source: str = ""
    ) -> Record:
        result: Record = old_work(name, main, prose, source)
        if prose and main is not None and hierarchical_action(name, main, source):
            result["canonical_name"] = name_form(main)
            result["parent_work"] = name_form(main)
            result["operation_detail"] = name
            result["hierarchy_rule"] = "explicit_masonry_technique"
        elif (
            prose
            and control_only(source)
            and (name_form(name).startswith("кладка ") or CONTROL.search(name))
        ):
            result["canonical_name"] = (
                "контроль качества кирпичной кладки"
                if re.search(r"кладк|кирпич", source, re.I)
                else result["canonical_name"]
            )
            result["hierarchy_rule"] = "explicit_control_predicate"
        return result

    def resource_parts(
        name: str, kind: str, quote: str, cells: Record | None = None, mention: str | None = None
    ) -> Record:
        result: Record = old_res(name, kind, quote, cells, mention)
        # v16 incorrectly appended brand to the Basic name. Preserve brand and
        # original full name, but use the shared base representation.
        original = base_resource_parts(name, kind, quote, cells, mention)
        result["canonical_name"] = original["canonical_name"]
        return result

    def excluded(work: str, resource: str, kind: str, quote: str) -> str | None:
        why: str | None = old_excluded(work, resource, kind, quote)
        if why:
            return why
        if kind == "material" and material_control_object(resource, quote):
            return "explicit_quality_control_object_not_consumed"
        if kind == "equipment" and transport_mismatch(work, resource, quote):
            return "explicit_transport_instrument_belongs_to_other_operation"
        return None

    def resource_name(name: str, kind: str, source: str) -> str:
        out: str = old_resource_name(name, kind, source)
        # Subject-specific aliases remain B2-only via v14's method dispatch.
        if (
            kind == "material"
            and name_form(name) in ("раствор для кладки", "раствор кладочный", "кладочный раствор")
            and re.search(r"кладк|кладочн", source, re.I)
        ):
            return "кладочный раствор"
        if (
            kind == "equipment"
            and name_form(name) in ("растворный ящик", "ящик для раствора")
            and re.search(r"раствор", source, re.I)
            and re.search(r"ящик", source, re.I)
        ):
            return "ящик для раствора"
        return out

    def reply(items: list[Record]) -> Record:
        return dict(raw=json.dumps({"items": items}, ensure_ascii=False), finish_reason="stop")

    def parse(
        row: Record,
        response: Record,
        method: str = "B0",
        base: list[Record] | None = None,
        inventory: Record | None = None,
        preserve_ids: bool = False,
    ) -> Record:
        if base is None:
            return old_parse(row, response, method, base, inventory, preserve_ids)
        try:
            answer = v.json_answer(response)
        except (ValueError, TypeError, KeyError, RecursionError):
            return old_parse(row, response, method, base, inventory, preserve_ids)
        updates = answer.get("update", [])
        if not isinstance(updates, list):
            return old_parse(row, response, method, base, inventory, preserve_ids)
        replacements = [u for u in updates if isinstance(u, dict) and "replacement" in u]
        if not replacements:
            return old_parse(row, response, method, base, inventory, preserve_ids)
        normal = {**answer, "update": [u for u in updates if u not in replacements]}
        current = [dict(x) for x in base]
        audit, approved = [], {}
        chunks = {s["span"]: s for s in v.segments(row)}
        conflicts = Counter(
            x.get("id")
            for k in ("update", "drop", "flag")
            for x in (answer.get(k, []) if isinstance(answer.get(k, []), list) else [])
            if isinstance(x, dict) and type(x.get("id")) is int
        )
        for edit in replacements:
            ident = edit.get("id")
            try:
                if type(ident) is not int or not 1 <= ident <= len(base) or conflicts[ident] != 1:
                    raise ValueError("unknown or conflicting replacement id")
                i = ident - 1
                original = current[i]
                span = original["span"]
                q = chunks[span]["quote"]
                evidence = edit.get("evidence")
                if not isinstance(evidence, str) or not evidence.strip() or evidence not in q:
                    raise ValueError("replacement requires verbatim evidence")
                proposal = edit["replacement"]
                if not isinstance(proposal, dict) or proposal.get("span", span) != span:
                    raise ValueError("replacement must stay in the same source span")
                if not all(
                    isinstance(proposal.get(k), str) and proposal[k].strip()
                    for k in ("work", "name", "type")
                ):
                    raise ValueError("replacement needs concrete work/name/type")
                # No unrelated identity substitution. Preserve the old resource
                # and attributes only if the evidence supports its same identity.
                if proposal["type"] != original["type"] or name_form(proposal["name"]) != name_form(
                    original["name"]
                ):
                    raise ValueError("resource identity replacement not established")
                if not match_words(proposal["name"], evidence):
                    raise ValueError("resource not evidenced in replacement quote")
                main = v.main_context(row)
                proposed_name = name_form(proposal["work"])
                # Only independently recognizable semantic cases may replace an edge.
                control = (
                    control_only(evidence)
                    and control_only(q)
                    and bool(re.search(r"контрол|провер", proposed_name))
                )
                hierarchy = hierarchical_action(original["work"], main, evidence) and (
                    proposed_name == name_form(main)
                )
                transport = (
                    original["type"] == "equipment"
                    and transport_mismatch(original["work"], proposal["name"], q)
                    and bool(transport_scope(proposal["work"], proposal["name"], q))
                    and not transport_mismatch(proposal["work"], proposal["name"], q)
                    and TRANSPORT_ACTION.match(proposed_name)
                )
                if not (control or hierarchy or transport):
                    raise ValueError("replacement not independently supported")
                if control and original["type"] == "material":
                    raise ValueError("material is not a control instrument")
                # A source span with multiple operations must not grant a replacement
                # merely because both entity labels occur somewhere in it.
                if control and not match_words(proposal["name"], evidence):
                    raise ValueError("control resource missing from evidence")
                candidate = dict(original, work=proposal["work"])
                candidate.pop("work_id", None)
                candidate.pop("work_mention", None)
                # All old numerical/conditional attributes remain; if unsupported
                # by the new operation, refuse instead of copying blindly.
                if any(
                    original.get(k) not in (None, {}, "")
                    for k in ("work_quantity", "work_unit", "attributes")
                ):
                    raise ValueError("work attributes require independent revalidation")
                validation = old_parse(
                    row, reply([candidate]), method, inventory=inventory, preserve_ids=True
                )
                if len(validation["relations"]) != 1:
                    raise ValueError("replacement failed full relationship validation")
                new_key = key(validation["relations"][0], strict=True)
                others = old_parse(
                    row,
                    reply([r for j, r in enumerate(current) if j != i]),
                    method,
                    inventory=inventory,
                    preserve_ids=True,
                )
                if any(key(r, strict=True) == new_key for r in others["relations"]):
                    raise ValueError("replacement would collide with another edge")
                current[i] = validation["draft"][0]
                approved[ident] = current[i]["edge_uid"]
                audit.append(
                    dict(
                        id=ident,
                        decision="replacement_validated",
                        evidence=evidence,
                        old=original,
                        new=current[i],
                    )
                )
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                audit.append(dict(id=ident, decision="replacement_rejected", reason=str(exc)))
        combined = dict(response, raw=json.dumps(normal, ensure_ascii=False))
        result = old_parse(row, combined, method, current, inventory, preserve_ids)
        # A later conflicting edit must not lose the original validated relation.
        accepted = {r["edge_uid"] for r in result["draft"]}
        if any(uid not in accepted for uid in approved.values()):
            result = old_parse(row, combined, method, base, inventory, preserve_ids)
            audit.append(dict(decision="replacement_rollback", reason="combined review collision"))
        result["edit_audit"] = audit + result["edit_audit"]
        return result

    def comparison(out: Path, rows: list[Record]) -> Record:
        record = old_comparison(out, rows)
        v.atomic(out / "comparison_v17.json", record)
        return record

    v.work_parts = work_parts
    v.resource_parts = resource_parts
    v.excluded_role = excluded
    v.resource_name = resource_name
    v.parse = parse
    p.comparison = comparison
    runner.BASE += (
        " Уровни: работа — самостоятельный технологический результат; операция — шаг;"
        " действие — приём. При явном «при кладке» не создавай новую работу"
        " для подгребания, осаживания, разравнивания. При «следит за», «проверяет»"
        " извлекай контроль, не саму кладку. Объект контроля не расходуемый материал."
        " Марка и модель — отдельные характеристики, не часть имени."
        " Связь подтверждай конкретной смысловой частью, не общим упоминанием."
        " Различай оборудование каждой транспортной операции; тара может участвовать в нескольких."
        " Проверь явно укладываемые и расходуемые материалы."
    )
    runner.INSTRUCTIONS["review"] = (
        "Проверь draft и unlinked_ids. ID глобальные числовые. Добавь только подтверждённое. "
        "update чисел требует точную цитату. Для замены неверной работы при том же ресурсе "
        'используй update: {"id":1,"replacement":{"work":"...","name":"...","type":"labor"},'
        '"evidence":"дословная цитата"}. Замена допустима при явном контроле или '
        "принадлежности действия к основной работе или явном средстве другой "
        "транспортной операции. Если не уверен, flag. "
        "drop только доказанный дубль или запрет с цитатой. "
        'Ответ {"add":[],"update":[],"drop":[],"flag":[]}.'
    )
