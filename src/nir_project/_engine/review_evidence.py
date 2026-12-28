"""Small final evidence pass: no annotations, metric scores, or fragment IDs.

Applied identically to B0/B1/B2 after v19.2 scope/graph repair. Preserve
alternative groups and existing relation identities. All changes carry evidence.
"""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Any

from nir_project._engine.context_graph import scoped_chunk
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.strict_attributes import explicit_attributes
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.core.schema import validate
from nir_project.data_io import Record

ROLE = r"[А-ЯA-Z]\s*[-–]\s*\d+"
GRADE = r"([1-9]\d*)\s*(?:-?(?:го|й|ый)\s*)?разряд\w*"
NEG = re.compile(r"запрещ|не допуска|не применя|не используй", re.I)
LIMIT = re.compile(
    r"\b(?:только|не менее|не более|при необходимости|при наличии|если|до\s+\d|"
    r"температур\w*|массе|влажност\w*|скорост\w*|глухих участков|"
    r"в один ярус|в условиях|одновременно|в случае)\b",
    re.I,
)


def normalized_source(text: str) -> str:
    return re.sub(r"\s*\u00ad\s*", "", text)


def local_operation(chunk: Record) -> str:
    content = chunk.get("content")
    if isinstance(content, dict):
        if "operation" in content.get("incomplete_columns", []):
            return ""
        value: str = content.get("cells", {}).get("operation", "")
        return value
    quote: str = chunk["quote"]
    return quote


def performer_text(chunk: Record) -> str:
    content = chunk.get("content")
    if isinstance(content, dict):
        if "performers" in content.get("incomplete_columns", []):
            return ""
        value: str = content.get("cells", {}).get("performers", "")
        return value
    quote: str = chunk["quote"]
    return quote


def worker_changes(rel: Record, chunk: Record) -> dict[str, tuple[int | None, str, str]]:
    resource = rel["resource"]
    if resource["type"] != "labor":
        return {}
    q = normalized_source(performer_text(chunk))
    if not q:
        return {}
    # A role label identifies a participant, not the required headcount.
    # Multiple role IDs may denote an explicitly allocated team; leave these
    # to the existing parser. Do not clear an explicitly stated headcount.
    markers = {re.sub(r"\s+", "", m[0]).upper() for m in re.finditer(r"\b" + ROLE + r"\b", q)}
    names = [
        m
        for m in re.finditer(r"[а-яё]+(?:-[а-яё]+)?", q, re.I | re.U)
        if match_words(resource["name"], m[0])
    ]
    role_for_resource = any(re.match(r"\s+" + ROLE + r"\b", q[m.end() :]) for m in names)
    numeric_count = any(
        re.search(r"(?:\b\d+|\bодин|\bодна|\bдва|\bдвое|\bтри)\s*$", q[: m.start()], re.I)
        for m in names
    )
    explicit_count = numeric_count or bool(
        re.search(
            r"\b(?:численность|количество|в количестве|состав звена|состав бригады|\d+\s*чел\.?)\b",
            q,
            re.I,
        )
    )
    changes: dict[str, tuple[int | None, str, str]] = {}
    if (
        role_for_resource
        and len(markers) == 1
        and resource.get("count") == 1
        and not explicit_count
    ):
        changes["count"] = (None, q, "role_identifier_not_headcount")

    # Direct profession + grade, no borrowing the next worker's grade.
    grades = []
    for m in names:
        g = re.match(r"\s+" + GRADE, q[m.end() :], re.I)
        if g:
            grades.append((int(g[1]), m.start(), m.end() + g.end()))
    if grades and len({g[0] for g in grades}) == 1:
        grade, start, end = grades[0]
        if resource.get("grade") is None:
            changes["grade"] = (grade, q[start:end], "adjacent_profession_grade")
        # A singular explicitly graded performer with an active verb denotes
        # one allocated worker, unlike a role abbreviation or generic roster.
        tail = q[end:]
        if (
            len(grades) == 1
            and not explicit_count
            and resource.get("count") is None
            and isinstance(chunk.get("content"), str)
            and re.match(
                r"\s*,?\s*(?:бер[её]т|раскладывает|укладывает|разравнивает|"
                r"выполняет|пода[её]т|устанавливает|вед[её]т|закрепляет)\b",
                tail,
                re.I,
            )
        ):
            changes["count"] = (1, q[start:end], "singular_explicit_performer")
    return changes


def work_changes(
    rel: Record, chunk: Record, heading: str, main: str
) -> dict[Any, tuple[Any, Any, str]]:
    """Only inherit a property for that same work, not a suboperation."""
    w = rel["work"]
    attrs = w.get("attributes") or {}
    h = explicit_attributes(normalized_source(heading))
    local = local_operation(chunk)
    # Full local operation is considered only when it names this work. A
    # technical property of a separate resource is not a work property.
    evidence_attrs = (
        explicit_attributes(normalized_source(local)) if match_words(w["name"], local) else {}
    )
    changes = {}
    if main and name_form(main) == name_form(w["name"]):
        for k, val in h.items():
            if k not in attrs and k not in evidence_attrs:
                changes[k] = (val, heading, "same_work_heading_property")
    elif main and isinstance(chunk.get("content"), dict):
        # A table operation is not the whole process from the title. Remove
        # values demonstrably copied from the parent and absent in the row.
        for k, val in h.items():
            if k in attrs and attrs[k] == val and k not in evidence_attrs:
                changes[k] = (None, heading, "parent_property_not_suboperation")
    return changes


def conditions_change(
    rel: Record, chunk: Record, main: str
) -> tuple[Any, str | Any, str] | tuple[None, Any, str] | tuple[str, str, str] | None:
    q = normalized_source(chunk["quote"])
    name = rel["work"]["name"]
    condition = rel.get("conditions")
    if condition and re.match(r"^при\s+", condition, re.I) and not LIMIT.search(condition):
        # Distinguish a repeated operation heading from a constraint. Require
        # matching work name, or the same title repeated directly in the text.
        bare = re.sub(r"^при\s+", "", condition, flags=re.I)
        bare = re.split(r",\s*как показано\s+на рисунке", bare, flags=re.I)[0].strip(" ,.:")
        pos = q.casefold().find(condition.casefold())
        previous = q[: max(pos, 0)]
        if (match_words(name, bare) and match_words(bare, name)) or (
            previous
            and len(bare.split()) >= 2
            and match_words(bare, previous)
            and re.match(r"^(?:кладк|раскладк|подач|установк|монтаж|укладк)", bare, re.I)
        ):
            return None, condition, "operation_heading_not_condition"

    # Load restrictions explicitly written in the operation cell belong to
    # the transport equipment for that row, not to the neighbouring row,
    # worker count or denominator. Canonical short text keeps full numeric
    # content; multiple different restrictions are preserved rather than
    # overwritten. The literal source remains in the audit.
    if (
        chunk.get("kind") in ("labor_norm", "work_volume")
        and rel["resource"]["type"] == "equipment"
    ):
        op = normalized_source(local_operation(chunk))
        local_name = rel["resource"]["name"]
        from nir_project._engine.operation_scope import inherited_tools

        if (match_words(local_name, op) or local_name in inherited_tools(chunk)) and re.match(
            r"^(?:подача|перемещение|транспортировка)\b", name, re.I
        ):
            matches = []
            for m in re.finditer(
                r"\b(?:при\s+)?(?:общей\s+)?массе?\s+(?:поднимаемого\s+)?груза\s+"
                r"(до|не более|не менее)\s*(\d+(?:[,.]\d+)?)\s*(т|кг)\b",
                op,
                re.I,
            ):
                matches.append(
                    (
                        "масса груза "
                        + m[1].lower()
                        + " "
                        + m[2].replace(".", ",")
                        + " "
                        + m[3].lower(),
                        m[0],
                    )
                )
            for m in re.finditer(
                r"\b(?:(до|по)\s+)?(\d+)\s*(?:шт\.?|штук)\s+на\s+поддоне\b", op, re.I
            ):
                matches.append(
                    (
                        (
                            ("до " if m[1] and m[1].lower() == "до" else "")
                            + m[2]
                            + " шт. на поддоне"
                        ),
                        m[0],
                    )
                )
            if len(matches) == 1:
                value, evidence = matches[0]
                # Do not replace a different or a compound condition.
                if (
                    not condition
                    or name_form(condition) == name_form(evidence)
                    or re.sub(r"[.\s]+", "", name_form(condition))
                    == re.sub(r"[.\s]+", "", name_form(value))
                ) and condition != value:
                    return value, evidence, "explicit_row_load_limit"
    if rel["resource"]["type"] == "norm" or condition:
        return None
    # Optional action from a list applies only to its own clause. Do not
    # distribute comma-delimited "при необходимости" to a whole operation.
    for source in [local_operation(chunk), *chunk.get("condition_context", [])]:
        if not source or NEG.search(source):
            continue
        for clause in re.split(r";|\n|(?<=[.!?])\s+(?=[А-ЯЁ])", source):
            if not (match_words(name, clause) or match_words(rel["resource"]["name"], clause)):
                continue
            candidates = re.findall(
                r"\bпри\s+(?:отрицательн\w*|положительн\w*|низк\w*|высок\w*)\s+температур\w*"
                r"|(?<=\()при\s+необходимости(?=\))",
                clause,
                re.I,
            )
            if len(set(candidates)) == 1 and (
                match_words(rel["resource"]["name"], clause) or candidates[0] != "при необходимости"
            ):
                return candidates[0], clause, "explicit_scoped_condition"
    return None


def excluded_relation(rel: Record, chunk: Record) -> None | str:
    s, w = rel["resource"], rel["work"]["name"]
    name, q = name_form(s["name"]), normalized_source(chunk["quote"])
    if s["type"] == "equipment":
        if name == name_form(w):
            return "work_mistaken_for_equipment"
        if chunk.get("kind") == "quality_control" and re.fullmatch(
            r"(?:журнал(?: общих)? работ|технический осмотр|"
            r"визуальный осмотр|измерительный контроль)",
            name,
        ):
            return "control_method_or_record_not_equipment"
        # Finish is a process, not the physical tool of the same name.
        if re.fullmatch(r"расшивка(?: для выпуклых и вогнутых швов)?", name):
            if re.search(
                r"\bрасшивк\w*\s+(?:(?:вертикальн\w*|горизонтальн\w*)\s+)?швов\b"
                r"|\bприступа\w*\s+к\s+расшивк",
                q,
                re.I,
            ) and not re.search(
                r"инструмент|\bрасшивкой\b|\b(?:посредством|с помощью)\s+расшивки", q, re.I
            ):
                return "finish_process_not_tool"
            # Tool captions define the parent activity, not an additional
            # operation inferred from the tool label.
            if re.search(r"\bинструмент\w*\s+для\b", q, re.I) and re.match(
                r"^расшивка\s+швов$", w, re.I
            ):
                return "tool_caption_not_separate_operation"
    if (
        s["type"] == "norm"
        and s.get("quantity") is None
        and re.search(
            r"\b(?:трудозатрат\w*|трудовых затрат)\b[^.!?]*\bпредставлен\w*\s+в таблиц", q, re.I
        )
    ):
        return "reference_to_norm_table_not_a_norm"
    return None


def collapse_shared_requirement(
    relations: list[Record], chunks: dict[str, list[Record]]
) -> tuple[list[Record], list[Record]]:
    """Collapse a Cartesian expansion of one collective equipment assertion.

    Require a complete repeated action x object x tool matrix, a coordinated
    action phrase, a contiguous object list and one shared obligation. Do not
    merge separate clauses, alternative groups, distinct quantities or
    resource-specific restrictions. The output retains *both* source actions.
    """
    by_quote = defaultdict(list)
    for i, r in enumerate(relations):
        by_quote[r["quote"]].append((i, r))
    replacements: dict[int, Record] = {}
    removed: set[int] = set()
    audit: list[Record] = []
    for quote, entries in by_quote.items():
        local: list[Record] = chunks.get(quote, [])
        if len(local) != 1 or local[0]["kind"] != "prose" or len(entries) < 8:
            continue
        q = normalized_source(quote)
        if NEG.search(q) or re.search(
            r"\b(?:или|либо|соответственно|каждому|для каждого)\b|;", q, re.I
        ):
            continue
        predicates = list(
            re.finditer(
                r"\b(?:необходимо|следует|надлежит)\s+(?:применять|использовать|предусмотреть)\b",
                q,
                re.I,
            )
        )
        if len(predicates) != 1:
            continue
        prefix = q[: predicates[0].start()]
        # A single sentence-level condition governs the collective requirement.
        if not re.search(r"\bпри\s+", prefix, re.I):
            continue
        matrix: defaultdict[str, dict[tuple[str, str], tuple[int, Record]]] = defaultdict(dict)
        failed = False
        for i, r in entries:
            if (
                r["resource"]["type"] != "equipment"
                or r.get("variant_id")
                or r.get("alternative_logic")
            ):
                failed = True
                break
            name = r["work"]["name"]
            action, _, obj = name.partition(" ")
            if (
                not obj
                or not match_words(action, prefix)
                or name_form(obj) not in name_form(prefix)
            ):
                failed = True
                break
            pair = (name_form(action), name_form(obj))
            resource = r["resource"]["name"]
            if pair in matrix[resource]:
                failed = True
                break
            matrix[resource][pair] = (i, r)
        if failed or len(matrix) < 2:
            continue
        pairs = set(next(iter(matrix.values())))
        actions = {a for a, _ in pairs}
        objects = {o for _, o in pairs}
        if (
            len(actions) != 2
            or len(objects) < 2
            or len(pairs) != len(actions) * len(objects)
            or any(set(group) != pairs for group in matrix.values())
        ):
            continue
        # The actions must be adjacent coordinands, not separate predicates.
        words = list(re.finditer(r"[а-яё]+", prefix, re.I))
        ordered_actions = None
        for j in range(len(words) - 2):
            if words[j + 1][0].lower() != "и":
                continue
            hits = [[a for a in actions if match_words(a, words[k][0])] for k in (j, j + 2)]
            if all(len(h) == 1 for h in hits) and hits[0] != hits[1]:
                ordered_actions = [hits[0][0], hits[1][0]]
                break
        if not ordered_actions:
            continue
        normalized_prefix = name_form(prefix)
        ordered_objects = sorted(objects, key=lambda o: normalized_prefix.find(o))
        if not re.search(
            r"\s*,\s*".join(re.escape(o) for o in ordered_objects[:-1])
            + r"\s*(?:,\s*)?и\s+"
            + re.escape(ordered_objects[-1]),
            normalized_prefix,
        ):
            continue
        # Verify that all fields (except the work's identity metadata) agree
        # within each tool group. Differing measured assignments stay separate.
        for group in matrix.values():
            values = [r for _, r in group.values()]
            first = values[0]
            if any(
                r["resource"] != first["resource"]
                or r["conditions"] != first["conditions"]
                or any(
                    r["work"].get(k) != first["work"].get(k)
                    for k in ("attributes", "quantity", "unit", "parent_work")
                )
                for r in values[1:]
            ):
                failed = True
                break
        if failed:
            continue
        joint_action = " и ".join(ordered_actions)
        joint_object = ", ".join(ordered_objects[:-1]) + " и " + ordered_objects[-1]
        name = joint_action + " " + joint_object
        for group in matrix.values():
            members = sorted(group.values(), key=lambda x: x[0])
            first_i, base = members[0]
            merged = copy.deepcopy(base)
            merged["work"].update(
                name=name,
                canonical_name=name,
                action=joint_action,
                object=joint_object,
                operation=name,
            )
            merged["work"]["operation_detail"] = name
            merged["work"]["original_name"] = "; ".join(r["work"]["name"] for _, r in members)
            merged["collective_requirement"] = {
                "evidence": quote,
                "component_works": [r["work"]["name"] for _, r in members],
            }
            replacements[first_i] = merged
            removed.update(i for i, _ in members[1:])
            audit.append(
                {
                    "action": "merge",
                    "reason": "single_collective_requirement_not_cartesian_product",
                    "evidence": quote,
                    "before": [r for _, r in members],
                    "after": merged,
                }
            )
    return [replacements.get(i, r) for i, r in enumerate(relations) if i not in removed], audit


def improve(v: RuntimeNamespace, row: Record, result: Record) -> Record:
    if not result or result.get("error"):
        return result
    # Alternative index/group semantics must not be changed by this patch.
    if result.get("alternative_expressions") or any(
        r.get("variant_id") or r.get("alternative_logic") for r in result["relations"]
    ):
        return result
    out = copy.deepcopy(result)
    chunks = {c["span"]: c for c in v.segments(row)}
    by_quote = defaultdict(list)
    for c in chunks.values():
        by_quote[c["quote"]].append(c)
    main = v.main_context(row)
    heading = (row.get("context") or "").split("\n")[0]
    kept, audit = [], []
    for old in out["relations"]:
        r = copy.deepcopy(old)
        matching = by_quote[r["quote"]]
        if len(matching) != 1 or matching[0]["kind"] == "non_assertion":
            kept.append(r)
            continue
        item = {
            "work": r["work"]["name"],
            "name": r["resource"]["name"],
            "type": r["resource"]["type"],
        }
        c = scoped_chunk(row, item, matching[0], chunks, out.get("inventory"))
        reason = excluded_relation(r, c)
        if reason:
            audit.append(
                {"action": "drop", "reason": reason, "evidence": r["quote"], "before": old}
            )
            continue
        edits = []
        for field, (value, evidence, reason) in worker_changes(r, c).items():
            r["resource"][field] = value
            edits.append(
                {
                    "field": "resource." + field,
                    "evidence": evidence,
                    "reason": reason,
                    "value": value,
                }
            )
        for field, (value, evidence, reason) in work_changes(r, c, heading, main).items():
            if value is None:
                r["work"]["attributes"].pop(field, None)
            else:
                r["work"]["attributes"][field] = value
            edits.append(
                {
                    "field": "work.attributes." + field,
                    "evidence": evidence,
                    "reason": reason,
                    "value": value,
                }
            )
        cond = conditions_change(r, c, main)
        if cond is not None:
            condition_value, evidence, reason = cond
            r["conditions"] = condition_value
            edits.append(
                {
                    "field": "conditions",
                    "evidence": evidence,
                    "reason": reason,
                    "value": condition_value,
                }
            )
        try:
            validate([r], row["text"])
        except (ValueError, TypeError, KeyError):
            r = old
        else:
            if edits:
                audit.append({"action": "update", "edits": edits, "before": old, "after": r})
        kept.append(r)
    kept, shared_audit = collapse_shared_requirement(kept, by_quote)
    audit.extend(shared_audit)
    validate(kept, row["text"])
    if out["relations"] and not kept:
        out["prior_semantic_status"] = out.get("semantic_status", out.get("status"))
        out["semantic_status"] = out["status"] = "partial"
        out["valid_empty"] = False
    out["relations"] = kept
    out["v193_evidence_audit"] = audit
    out.setdefault("stage_predictions", {})["v193_final"] = copy.deepcopy(kept)
    return out
