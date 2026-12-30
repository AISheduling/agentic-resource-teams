"""Source-only conservative postprocessing. Never reads reference relations."""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Iterator

from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.core.schema import validate, validate_fragment
from nir_project.data_io import Record
from nir_project.evaluation.metrics import key, score


def parent_from_text(text: str) -> str | None:
    m = re.search(
        "работы по (?:каменной |кирпичной )?кладке ([^:;.]+?) выполняются в следующей "
        "последовательности",
        text,
        re.I,
    )
    return "кладка " + m[1].lower() if m else None


def transform(row: Record, result: Record) -> Record:
    out = copy.deepcopy(result)
    audit = []
    seen = set()
    rels = []
    for r in out["relations"]:
        w, s, q = r["work"], r["resource"], r["quote"]
        before = copy.deepcopy(r)
        parent = (
            parent_from_text(q) or parent_from_text(row["text"])
            if re.search(r"последовательност", row["text"], re.I)
            else parent_from_text(q)
        )
        if (
            parent
            and re.match(
                r"установк|натягивани|раскладывани|перелопачивани|расстилани|разравнивани|укладк",
                w["name"],
            )
            and not re.search(r"перемыч|балк|плит", w["name"])
            and match_words(s["name"], q)
        ):
            w["operation_detail"] = w["name"]
            w["parent_work"] = parent
            w["name"] = parent
            # Only attach condition to its own semicolon-delimited operation.
            if (
                re.search(r"при необходимости", q)
                and re.search(r"рейк", s["name"])
                and any(
                    match_words(s["name"], c) and "при необходимости" in c for c in q.split(";")
                )
            ):
                r["conditions"] = "при необходимости"
        if s["type"] == "labor" and re.search(r"после осмотра", q, re.I):
            tail = re.split(r"после осмотра", q, flags=re.I)[-1]
            if match_words(s["name"], tail) and re.search(r"подмост", tail, re.I):
                w["name"] = "осмотр подмостей"
                if re.search(r"совместно с бригадиром", tail, re.I) and s["name"] in (
                    "прораб",
                    "мастер",
                ):
                    r["conditions"] = "совместно с бригадиром"
        # Explicit work characteristics from the heading, only for masonry work.
        ctx = row.get("context") or ""
        if (
            not r.get("source_attributes_validated")
            and re.match(r"кладка|кирпичная кладка", w["name"])
            and match_words(w["name"], ctx)
        ):
            attrs = w["attributes"]
            m = re.search(r"толщиной\s+(\d+(?:[,.]\d+)?)\s*(мм|см)\b", ctx, re.I)
            if m:
                attrs.setdefault(
                    "thickness_mm",
                    float(m[1].replace(",", ".")) * (10 if m[2].lower() == "см" else 1),
                )
            if re.search(r"с армированием", ctx, re.I):
                attrs.setdefault("reinforced", True)
            if re.search(r"с проемами|с проёмами", ctx, re.I):
                attrs.setdefault("openings", True)
            for pattern, value in [
                (r"под штукатурку", "под штукатурку"),
                (r"односторонн\w+ расшивк", "односторонняя расшивка швов"),
                (r"с расшивкой швов", "расшивка швов"),
            ]:
                if re.search(pattern, ctx, re.I):
                    attrs.setdefault("finish", value)
                    break
        # Material consumption caption explicitly establishes the work basis.
        m = re.search(
            r"потребность в материалах на\s+(\d+(?:[,.]\d+)?)\s*м[³3]\s+кладки", ctx, re.I
        )
        if (
            not r.get("source_attributes_validated")
            and m
            and s["type"] == "material"
            and re.match(r"кладка", w["name"])
            and s.get("per_quantity") is None
            and s.get("per_unit") is None
        ):
            s["per_quantity"], s["per_unit"] = float(m[1].replace(",", ".")), "м³"
        if w["name"] != before["work"]["name"]:
            w["canonical_name"] = w["name"]
        action, _, obj = w["name"].partition(" ")
        w["action"], w["object"] = action, obj or None
        try:
            validate([r], row["text"])
        except (ValueError, TypeError, KeyError) as exc:
            audit.append({"decision": "postprocess_rollback", "reason": str(exc)[:160]})
            r = before
            try:
                validate([r], row["text"])
            except (ValueError, TypeError, KeyError) as invalid:
                audit.append({"decision": "invalid_original", "reason": str(invalid)[:160]})
                continue
            w, s, q = r["work"], r["resource"], r["quote"]
        # Only merge identical attributes and same evidence, never alternatives or distinct table
        # rows.
        identity = (
            key(r, True),
            r.get("variant_id"),
            r.get("table_row_uid"),
            q,
            repr(s.get("technical_characteristics")),
            repr(s.get("brand")),
            repr(s.get("model")),
            repr(r.get("norm_component")),
        )
        if not r.get("variant_id") and not r.get("table_row_uid") and identity in seen:
            audit.append({"decision": "duplicate_hierarchy_edge", "old": before})
            continue
        seen.add(identity)
        if r != before:
            audit.append({"decision": "source_postprocess", "old": before, "new": r})
        rels.append(r)
    out["relations"] = rels
    out["v18_audit"] = audit
    # Status reflects final graph and remaining issues, not merely the last reply.
    execution = out.get("execution_status", "unknown")
    issues = bool(
        out.get("status") in ("partial", "invalid_response")
        or out.get("primary_status") in ("partial", "invalid_response")
        or out.get("review_status") in ("partial", "invalid_response", "incomplete")
        or any(not x.get("quality_ok", False) for x in out.get("stage_batches", {}).values())
        or out.get("primary_rejected_relations")
        or out.get("inventory", {}).get("rejected")
        or out.get("unlinked_resources")
        or out.get("inventory_error")
        or out.get("rejected_relations")
        or any(x.get("decision") in ("invalid_original", "postprocess_rollback") for x in audit)
        or any(
            x.get("decision") in ("needs_adjudication", "retained")
            for x in out.get("edit_audit", [])
        )
    )
    if execution == "partial" or issues:
        out["semantic_status"] = "partial" if rels else "invalid_response"
    elif rels:
        out["semantic_status"] = "ok"
    elif (
        out.get("primary_status") == "invalid_response"
        or out.get("review_status") == "invalid_response"
    ):
        out["semantic_status"] = "invalid_response"
    else:
        out["semantic_status"] = "empty"
    # Keep the official evaluator status conservative for unresolved malformed responses.
    if out.get("status") == "invalid_response" and not rels:
        out["semantic_status"] = "invalid_response"
    out["status"] = out["semantic_status"]
    out["valid_empty"] = out["semantic_status"] == "empty" and execution == "completed"
    out["execution_status"] = execution
    return out


def official_rows(gold: Record, pred: Record) -> Iterator[Record]:
    for fid, row in gold.items():
        expected = validate_fragment(row)
        p = pred.get(fid, {})
        try:
            if p.get("error") or p.get("status") == "invalid_response":
                raise ValueError("failed extraction")
            actual = validate(p["relations"], row["text"])
        except (ValueError, KeyError, TypeError):
            actual = []
        g, a = Counter(map(key, expected)), Counter(map(key, actual))
        yield dict(
            fragment_id=fid,
            expected=list(g.elements()),
            predicted=list(a.elements()),
            missed=list((g - a).elements()),
            extra=list((a - g).elements()),
            basic=score({fid: expected}, {fid: actual}),
            strict=score({fid: expected}, {fid: actual}, True),
        )


def repair_references(item: object, inventory: Record) -> object:
    """Resolve only unambiguous same-span references; never guess an endpoint."""
    if not isinstance(item, dict):
        return item
    x = dict(item)
    if isinstance(x.get("span"), str) and x["span"].isdigit():
        x["span"] = int(x["span"])
    for field, family, name in [("work_id", "works", "work"), ("resource_id", "resources", "name")]:
        if not x.get(field):
            continue
        candidates = [e for e in inventory.get(family, []) if e["span"] == x.get("span")]
        explicit = isinstance(x.get(name), str) and bool(x[name].strip())

        def agrees(
            e: Record, explicit: bool = explicit, name: str = name, family: str = family
        ) -> bool:
            return (not explicit or name_form(e["name"]) == name_form(x[name])) and (
                family == "works" or x.get("type", e.get("type")) == e.get("type")
            )

        exact = [e for e in candidates if e["id"] == x[field] and agrees(e)]
        aliases = [e for e in candidates if str(x[field]) in e.get("source_ids", []) and agrees(e)]
        named = [e for e in candidates if explicit and agrees(e)]
        if len(exact) == 1:
            x[field] = exact[0]["id"]
        elif len(aliases) == 1:
            x[field] = aliases[0]["id"]
        elif len(aliases) > 1:
            opposite = "resource_id" if field == "work_id" else "work_id"
            otherfamily = "resources" if field == "work_id" else "works"
            other = [
                e
                for e in inventory.get(otherfamily, [])
                if e["span"] == x.get("span") and e["id"] == x.get(opposite)
            ]
            if len(other) == 1:
                linked = [
                    e
                    for e in aliases
                    if any(
                        edge.get(field) == e["id"] and edge.get(opposite) == other[0]["id"]
                        for edge in inventory.get("links", [])
                    )
                ]
                if len(linked) == 1:
                    x[field] = linked[0]["id"]
            # Leave unresolved aliases unbound, rather than attaching by position.

        elif len(named) == 1:
            x[field] = named[0]["id"]
        elif explicit and (
            family == "works" or x.get("type") in ("labor", "material", "equipment", "norm")
        ):
            x.pop(field)  # independently ground the name, never guess an entity

    return x


def explicit_attributes(text: str) -> Record:
    """Only unambiguous, typed work properties from a local source."""
    attrs: Record = {}
    vals = {
        (float(m[1].replace(",", ".")) * (10 if m[2].lower() == "см" else 1))
        for m in re.finditer(r"толщин\w*\s+(\d+(?:[,.]\d+)?)\s*(мм|см)\b", text, re.I)
    }
    if len(vals) == 1:
        attrs["thickness_mm"] = vals.pop()
    if re.search(r"\bс армированием\b", text, re.I) and not re.search(
        r"без армирования", text, re.I
    ):
        attrs["reinforced"] = True
    if re.search(r"\bбез армирования\b", text, re.I) and not re.search(
        r"с армированием", text, re.I
    ):
        attrs["reinforced"] = False
    if re.search(r"\bс про[её]мами\b", text, re.I):
        attrs["openings"] = True
    if re.search(r"\bпод штукатурку\b", text, re.I):
        attrs["finish"] = "под штукатурку"
    if re.search(r"\bбез про[её]мов\b", text, re.I) and "openings" not in attrs:
        attrs["openings"] = False
    for field, pattern in [
        ("height_mm", "высот"),
        ("length", "длин"),
        ("area", "площад"),
        ("volume", "объ[её]м"),
    ]:
        # Height is millimetres; other numeric attributes are in SI.
        values = set()
        for m in re.finditer(pattern + r"\w*\s+(\d+(?:[,.]\d+)?)\s*(мм|см|м[²³23]?)\b", text, re.I):
            value = float(m[1].replace(",", "."))
            unit = m[2].lower()
            expected = {
                "height_mm": {"мм", "см", "м"},
                "length": {"мм", "см", "м"},
                "area": {"м²", "м2"},
                "volume": {"м³", "м3"},
            }[field]
            if unit in expected:
                values.add(
                    value
                    * (
                        {"мм": 1, "см": 10, "м": 1000}[unit]
                        if field == "height_mm"
                        else {"мм": 0.001, "см": 0.01}.get(unit, 1)
                    )
                )
        if len(values) == 1:
            attrs[field] = values.pop()
    return attrs


def review_attributes(
    base: list[Record], answer: Record, chunks: dict[int, Record]
) -> tuple[list[Record], Record, list[Record]]:
    """Apply only source-verbatim condition and typed property additions.
    Return an audit and strip handled fields before legacy edit validation.
    """
    current = copy.deepcopy(base)
    response = copy.deepcopy(answer)
    audit: list[Record] = []
    if not isinstance(response.get("update"), list):
        return current, response, audit
    counts = Counter(
        x.get("id")
        for k in ("update", "drop", "flag")
        for x in (response[k] if isinstance(response.get(k), list) else [])
        if isinstance(x, dict) and type(x.get("id")) is int
    )
    for edit in response["update"]:
        if not isinstance(edit, dict) or "replacement" in edit:
            continue
        ident = edit.get("id")
        evidence = edit.get("evidence")
        if (
            type(ident) is not int
            or not 1 <= ident <= len(current)
            or counts[ident] != 1
            or not isinstance(evidence, str)
            or not evidence
        ):
            continue
        item = current[ident - 1]
        chunk = chunks.get(item["span"], {})
        from nir_project._engine.context_graph import scoped_chunk
        from nir_project._engine.strict_attributes import condition_supported

        neighbours = scoped_chunk(
            {}, item, chunk | {"span": item["span"], "kind": chunk.get("kind", "prose")}, chunks
        )["condition_context"]
        chunk = dict(chunk, condition_context=neighbours)
        if evidence not in chunk.get("quote", "") and not any(evidence in c for c in neighbours):
            continue
        if any(
            k in edit and edit[k] != item.get(k)
            for k in ("work", "name", "type", "span", "work_id", "resource_id", "variant_id")
        ):
            continue
        from nir_project._engine.strict_attributes import attribute_updates

        supported_updates = attribute_updates(item, edit, chunk)
        for field, value in supported_updates.items():
            item[field] = value
            edit.pop(field)
            audit.append(
                dict(id=ident, decision="typed_attribute_grounded", field=field, evidence=evidence)
            )
        if "conditions" in edit:
            c = edit["conditions"]
            if condition_supported(item, c, chunk, evidence):
                item["conditions"] = c
                edit.pop("conditions")
                audit.append(dict(id=ident, decision="condition_grounded", evidence=evidence))
        if isinstance(edit.get("attributes"), dict) and (
            (match_words(item["work"], evidence) and evidence in chunk.get("quote", ""))
            or any(evidence in c and match_words(item["work"], c) for c in neighbours)
        ):
            from nir_project._engine.relation_validation import evidence_candidates

            _, candidates = evidence_candidates(
                item,
                dict(
                    chunk, quote=evidence, content=evidence, work_context="", condition_context=[]
                ),
            )
            supported = {
                k: vals[0][0] for k, vals in candidates.items() if len({v for v, _ in vals}) == 1
            }
            accepted = {
                k: val
                for k, val in edit["attributes"].items()
                if k in supported and supported[k] == val
            }
            if accepted:
                item["attributes"] = {**item.get("attributes", {}), **accepted}
                for k in accepted:
                    edit["attributes"].pop(k)
                if not edit["attributes"]:
                    edit.pop("attributes")
                audit.append(
                    dict(
                        id=ident,
                        decision="attributes_grounded",
                        fields=list(accepted),
                        evidence=evidence,
                    )
                )
    response["update"] = [
        e
        for e in response["update"]
        if not isinstance(e, dict) or any(k not in ("id", "evidence", "reason") for k in e)
    ]

    return current, response, audit


def reconcile_alternatives(row: Record, result: Record) -> Record:
    """Labels are local. Merge only adjacent members with a literal choice,
    same work/type/condition and no conflicting group memberships."""
    import hashlib

    rels = result["relations"]
    text = row["text"]
    # Independent source clauses delimit alternatives; every disjunct must
    # uniquely name a member. Do not merge across unrelated clauses.
    for m in re.finditer(r"[^;\n]+?(?:[.!?](?=\s+[А-ЯЁ]|$)|(?=;|\n|$))", text):
        scope = m[0].strip()
        choices = re.split(r"\b(?:или|либо)\b", scope, flags=re.I)
        if len(choices) < 2 or len(scope) > 1200:
            continue
        candidates: dict[tuple[str, str, str | None], list[int]] = {}
        for i, r in enumerate(rels):
            # Compound logic is represented separately, never flattened.
            if r.get("alternative_logic"):
                continue
            # Quote can include the enclosing clause or be its literal subspan.
            if not (r["quote"] in scope or scope in r["quote"]):
                continue
            k = (r["work"]["name"], r["resource"]["type"], r.get("conditions"))
            candidates.setdefault(k, []).append(i)
        for k, ids in candidates.items():
            groups = [
                [i for i in ids if match_words(rels[i]["resource"]["name"], c)] for c in choices
            ]
            if not all(len(g) == 1 for g in groups):
                continue
            members = {g[0] for g in groups}
            if len(members) != len(choices):
                continue
            previous = {rels[i].get("variant_id") for i in members} - {None}
            if any(
                r.get("variant_id") in previous and i not in members for i, r in enumerate(rels)
            ):
                continue
            label = (
                next(iter(previous))
                if len(previous) == 1
                else "choice:"
                + hashlib.sha256((str(m.start()) + str(k) + scope).encode()).hexdigest()[:16]
            )
            for i in members:
                rels[i]["variant_id"] = label
            result.setdefault("v18_audit", []).append(
                {
                    "decision": "explicit_cross_group_alternative",
                    "evidence": scope,
                    "members": sorted(members),
                }
            )
    return result
