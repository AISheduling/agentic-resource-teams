"""One post-review path for live runs and archived diagnostic inputs.

No gold, split ID, evaluator, or baseline prediction is used for extraction.
Recovery requires a model proposal and independently scoped source support.
"""

# ruff: noqa: E501  # Literal model prompts and source-pattern contracts.
from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator, Sequence
from typing import Any

from nir_project._engine.attribute_validation import apply_fields, flat
from nir_project._engine.context_graph import scoped_chunk
from nir_project._engine.continuations import continuation_support
from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.frame_contract import normalize_item
from nir_project._engine.model_repair import (
    canonical_work,
    source_support,
    table_fields,
    verified_work,
)
from nir_project._engine.norm_geometry import same_entity
from nir_project._engine.norm_recovery import repair as norm_repair
from nir_project._engine.norm_recovery import resource_matches, work_matches
from nir_project._engine.operation_frames import edge
from nir_project._engine.relation_quality import (
    identity_label,
    relation_signature,
    rename_work,
    source_exclusion,
)
from nir_project._engine.relation_validation import validate as validate_fields
from nir_project._engine.role_recovery import (
    local_proof,
    object_not_resource,
    operation_match,
    source_role_fix,
)
from nir_project._engine.role_recovery import (
    resource_same as resource_same,
)
from nir_project.core.grounding import match_words
from nir_project.core.response_json import decode_response
from nir_project.core.schema import validate
from nir_project.core.table_roles import row_uid
from nir_project.data_io import Record

RESOURCE_FIELDS = ("quantity", "unit", "grade", "count", "per_quantity", "per_unit")
ATTRIBUTE_FIELDS = (
    *RESOURCE_FIELDS,
    "work_quantity",
    "work_unit",
    "conditions",
    "attributes",
    "variant_id",
)
NEG = re.compile(
    r"\b(?:запрещается|не допускается|не применять|не использовать|не применяется|не используется|вместо)\b",
    re.I,
)


def owner(row: Record, chunks: list[Record], rel: Record) -> Record | None:
    """Prefer stable row IDs and exact coordinates to repeated literal quotes."""
    loc = rel.get("evidence_locator") or {}
    target = row.get("text_locator") or {}
    if (
        target
        and loc.get("doc_id") == target.get("doc_id")
        and loc.get("page") == target.get("page")
    ):
        start, end = loc.get("start"), loc.get("end")
        if isinstance(start, int) and isinstance(end, int):
            matches = [
                c
                for c in chunks
                if target["start"] + c["start"] <= start < end <= target["start"] + c["end"]
                and rel.get("quote") in c["quote"]
            ]
            if len(matches) == 1:
                return matches[0]
    uid = rel.get("table_row_uid")
    if uid:
        matches = [
            c
            for c in chunks
            if c.get("table_id") and row_uid(row, c) == uid and rel.get("quote") in c["quote"]
        ]
        if len(matches) == 1:
            return matches[0]
    matches = [c for c in chunks if rel.get("quote") and rel["quote"] in c["quote"]]
    return matches[0] if len(matches) == 1 else None


def entity_pool(result: Record, attempts: Sequence[Record] = ()) -> Record:
    inv = result.get("inventory") or {}
    out = {k: list(inv.get(k, [])) for k in ("works", "resources")}
    for q in inv.get("quarantined_candidates", []):
        if q.get("family") in out and isinstance(q.get("candidate"), dict):
            out[q["family"]].append(q["candidate"])
    # Raw inventory is retained even if the historical support filter rejected it.
    # ID namespaces remain batch-local: use raw names for recovery only and
    # never let a raw W1 shadow a canonical W1 from another batch.
    for a in attempts:
        if (
            not str(a.get("phase", "")).startswith("inventory_rows_")
            or a.get("finish_reason") != "stop"
        ):
            continue
        try:
            body, _ = decode_response(a)
        except (ValueError, KeyError, TypeError):
            continue
        for family in out:
            for e in body.get(family, []) or []:
                if (
                    isinstance(e, dict)
                    and isinstance(e.get("name"), str)
                    and type(e.get("span")) is int
                ):
                    out[family].append(
                        dict(e, id=str(a["phase"]) + ":" + str(e.get("id")), origin="raw_inventory")
                    )
    return out


def resolve_item(item: object, pool: Record, keep_ids: bool = False) -> Record | None:
    """ID resolution is row-local and unambiguous. Never guess from a suffix
    shared by unrelated batches; explicit named items may be revalidated.
    """
    if not isinstance(item, dict):
        return None
    x = copy.deepcopy(item)
    span = x.get("span")
    if isinstance(span, str) and span.isdigit():
        span = int(span)
    if type(span) is not int:
        return None
    x["span"] = span
    normalized = normalize_item(x, {"spans": {str(span): None}, "inventory": pool})
    assert isinstance(normalized, dict)
    x = normalized
    for field, family, name in (("work_id", "works", "work"), ("resource_id", "resources", "name")):
        ident = x.get(field)
        explicit = x.get(name)
        resolved_id = None
        if ident:
            ents = [
                e
                for e in pool[family]
                if e.get("span") == span
                and (
                    str(ident) == str(e.get("id"))
                    or str(ident) in map(str, e.get("source_ids", []))
                )
                and (not explicit or same_entity(explicit, e.get("name")))
                and (family == "works" or x.get("type") in (None, e.get("type")))
            ]
            exact = [e for e in ents if str(e.get("id")) == str(ident)]
            if exact:
                ents = exact
            names = {(e.get("name"), e.get("type")) for e in ents}
            if len(names) == 1:
                e = ents[0]
                if len({a.get("id") for a in ents}) == 1:
                    resolved_id = e.get("id")
                x[name] = e["name"]
                if family == "resources":
                    x["type"] = e["type"]
                    x.setdefault("mention", e.get("mention"))
                else:
                    x.setdefault("work_mention", e.get("mention"))
            elif not isinstance(explicit, str) or not explicit.strip():
                return None
        if not isinstance(x.get(name), str) or not x[name].strip():
            return None
        if keep_ids and resolved_id:
            x[field] = resolved_id
        else:
            x.pop(field, None)
    if x.get("type") not in {"labor", "equipment", "material", "norm"}:
        return None
    return x


def pair_item(w: Record, r: Record, span: int | None) -> Record:
    return dict(
        span=span,
        work=w.get("name"),
        name=r.get("name"),
        type=r.get("type"),
        **{f: r[f] for f in RESOURCE_FIELDS if r.get(f) is not None},
    )


def model_proposals(
    result: Record, attempts: Sequence[Record], chunks: list[Record]
) -> Iterator[tuple[str, Record, Record | None]]:
    from nir_project._engine.norm_recovery import inventory_pairs, raw_inventory_pairs

    pool = entity_pool(result, attempts)
    for origin, inv in (
        ("inventory_link", result.get("stage_predictions", {}).get("inventory", {})),
    ):
        for w, r, sp in inventory_pairs(inv):
            yield origin, pair_item(w, r, sp), None
    for w, r, sp in raw_inventory_pairs(attempts):
        yield "raw_inventory_link", pair_item(w, r, sp), None
    for attempt in attempts:
        phase = str(attempt.get("phase", ""))
        if not phase.startswith(("primary", "review")) or attempt.get("finish_reason") != "stop":
            continue
        try:
            body, _ = decode_response(attempt)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        raw_items = list(body.get("items" if phase.startswith("primary") else "add", []) or [])
        if phase.startswith("review"):
            for edit in body.get("update", []) or []:
                if not isinstance(edit, dict) or not isinstance(edit.get("replacement"), dict):
                    continue
                evidence = edit.get("evidence")
                owners = [
                    c
                    for c in chunks
                    if isinstance(evidence, str) and evidence and evidence in c["quote"]
                ]
                if len(owners) == 1:
                    raw_items.append(dict(edit["replacement"], span=owners[0]["span"]))
        for raw in raw_items:
            item = resolve_item(raw, pool)
            if item:
                yield "raw_" + phase, item, None
            else:
                # Resolve a raw alias only within the corresponding inventory
                # batch; multiple attempts that disagree are not evidence.
                suffix = phase.replace("primary_rows_", "").replace("review_rows_", "")
                local: dict[str, list[Record]] = {family: [] for family in pool}
                for e_family in local:
                    for e in pool[e_family]:
                        prefix = "inventory_rows_" + suffix + ":"
                        if str(e.get("id", "")).startswith(prefix):
                            local[e_family].append(dict(e, id=e["id"][len(prefix) :]))
                item = resolve_item(raw, local)
                if item:
                    yield "raw_batch_" + phase, item, None
    for stage in ("primary_rejected_relations", "rejected_relations", "filtered"):
        for rejected in result.get(stage, []) or []:
            item = resolve_item(rejected.get("item"), pool)
            if item:
                yield stage, item, None
    for raw in result.get("draft", []):
        item = resolve_item(raw, pool)
        if item:
            yield "accepted_draft", item, None


def scoped_work(v: RuntimeNamespace, row: Record, c: Record) -> str | None:
    ctx = c.get("v1912_continuation")
    if ctx:
        canonical: str = ctx["canonical"]
        return canonical
    content = c.get("content")
    if not isinstance(content, dict):
        return None
    d = content.get("cells", {})
    literal = verified_work(c)
    if (
        not literal
        and c["kind"] in ("labor_norm", "labor_graph", "work_volume")
        and "operation" not in content.get("incomplete_columns", [])
    ):
        literal = d.get("operation")
    if not literal and c["kind"] in ("labor_norm", "labor_graph", "work_volume", "equipment"):
        col = "purpose" if c["kind"] == "equipment" else "operation"
        proof = content.get("v1912_row_context", {}).get(col)
        if proof:
            literal = proof.get("text")
    if literal:
        from nir_project._engine.operation_scope import operation_name
        from nir_project._engine.relation_quality import row_operation
        from nir_project.core.canonical_naming import work_parts

        if c["kind"] in {"labor_norm", "labor_graph", "work_volume"}:
            op = row_operation(c)
            if op:
                return operation_name(op)
        canonical_name: str = work_parts(literal, None, False, literal)["canonical_name"]
        return canonical_name
    if c["kind"] in ("materials", "materials_per_m3", "material", "equipment"):
        main: str | None = v.main_context(row)
        return main
    return None


def work_agrees(a: str, b: str) -> bool:
    if not a or not b:
        return False
    return same_entity(a, b) or operation_match(a, b)


def local_pair(v: RuntimeNamespace, row: Record, c: Record, item: Record) -> Record | None:
    """Positive evidence for the *pair*, not mere co-occurrence of names."""
    if c["kind"] == "non_assertion":
        return None
    if NEG.search(c["quote"]):
        # Do not let a prohibition in a neighboring clause hide an explicit
        # positive assertion. A candidate must belong to a positive clause.
        clauses = [q for q in re.split(r"[;.!?]\s+", c["quote"]) if match_words(item["name"], q)]
        if not clauses or any(NEG.search(q) for q in clauses):
            return None
    w = {"name": item["work"]}
    r = {"name": item["name"], "type": item["type"], "grade": item.get("grade")}
    d = c.get("v195_norm", {})
    if d:
        return (
            item
            if d.get("status") == "verified" and work_matches(w, d) and resource_matches(r, c)
            else None
        )
    for f in local_proof(row, c):
        if (
            resource_same(r, f["resource"])
            and work_agrees(w["name"], f["work"]["name"])
            and not object_not_resource(f, c)
        ):
            return dict(item, work=f["work"]["name"], name=f["resource"]["name"])
    if c["kind"] == "prose":
        q = c["quote"]
        antecedent = c.get("v1912_antecedent")
        use = re.search(r"\b(?:использу\w*|применя\w*|потребу\w*|необходим\w*|требу\w*)", q, re.I)
        # Explicit anaphora plus a use predicate and single named antecedent.
        if (
            antecedent
            and use
            and r["type"] in ("equipment", "material")
            and match_words(w["name"], antecedent["quote"])
            and match_words(r["name"], q)
            and v.entity_supported(row, r, r["type"], c)
        ):
            return item
        # Passive instrument/agent with explicit local means marker. This
        # preserves passive syntax without pairing arbitrary adjacent nouns.
        passive = re.search(
            r"\b(?:выполня\w*ся|производ\w*ся|осуществля\w*ся|устанавлива\w*ся|пода[её]тся|доставля\w*ся)\b",
            q,
            re.I,
        )
        if (
            passive
            and re.search(r"\b(?:с помощью|посредством|при помощи)\b", q, re.I)
            and r["type"] == "equipment"
        ):
            tail = re.split(r"\b(?:с помощью|посредством|при помощи)\b", q, maxsplit=1, flags=re.I)
            if (
                len(tail) == 2
                and match_words(w["name"], tail[0])
                and match_words(r["name"], tail[1])
                and v.entity_supported(row, r, r["type"], c)
            ):
                return item
    local = scoped_work(v, row, c)
    if not local or not (
        work_agrees(w["name"], local)
        or continuation_support(w, "work", c)
        or source_support(w, "work", c)
    ):
        return None
    # Resource cells, performer/measure columns and explicit inherited tools.
    content = c.get("content", {})
    cells = content.get("cells", {})
    missing = content.get("incomplete_columns", [])
    typ = r["type"]
    columns = {
        "material": ("material",),
        "equipment": ("equipment", "purpose"),
        "labor": ("performers", "labor"),
        "norm": ("time_norm", "labor_cost_person_hour", "labor_cost_person_min"),
    }
    allowed = False
    if typ == "norm":
        allowed = any(k in cells and k not in missing for k in columns[typ]) and v.entity_supported(
            row, r, typ, c
        )
    else:
        allowed = any(
            k in cells and k not in missing and match_words(r["name"], cells[k])
            for k in columns[typ]
        )
        if typ == "equipment":
            allowed |= continuation_support(r, typ, c)
        if c["kind"] in ("labor_norm", "labor_graph", "work_volume") and typ == "equipment":
            allowed |= bool(
                match_words(r["name"], cells.get("operation", ""))
                and v.entity_supported(row, r, typ, c)
            )
    if not allowed and source_support(r, typ, c):
        allowed = True
    if not allowed:
        return None
    candidate = dict(item, work=local, name=r["name"])
    return candidate


def unlinked_proposals(
    v: RuntimeNamespace,
    row: Record,
    chunks: list[Record],
    result: Record,
    attempts: Sequence[Record] = (),
) -> Iterator[tuple[str, Record, None]]:
    pool = entity_pool(result, attempts)
    for r in pool["resources"]:
        c = next((c for c in chunks if c["span"] == r.get("span")), None)
        if not c or r.get("origin") == "pdf_cell" or r.get("type") not in v.KINDS:
            continue
        # A complete row with an explicit governing operation is a unique
        # binding. Prose must have one matching source-role frame instead.
        work = scoped_work(v, row, c)
        if work and local_pair(v, row, c, pair_item({"name": work}, r, c["span"])):
            yield "unlinked_inventory_verified_row", pair_item({"name": work}, r, c["span"]), None
        else:
            frames = [
                f
                for f in local_proof(row, c)
                if resource_same(r, f["resource"]) and not object_not_resource(f, c)
            ]
            names = {f["work"]["name"] for f in frames}
            if len(names) == 1:
                yield (
                    "unlinked_inventory_unique_clause",
                    pair_item({"name": next(iter(names))}, r, c["span"]),
                    None,
                )


def materialize(
    row: Record, c: Record, item: Record, chunks: list[Record], inventory: Record | None = None
) -> Record:
    """Construct only a pair already proven by local_pair(). Never re-run
    the old entity gate, and never trust model attribute values by default."""
    r = edge(item["work"], item["name"], item["type"], c["quote"])
    frames = [f for f in local_proof(row, c) if matching(f, r)]
    if len(frames) == 1:
        r = copy.deepcopy(frames[0])
    values = flat(r)
    # Attribute proposals are validated jointly against this row's scope.
    for k in ATTRIBUTE_FIELDS:
        if k in item and item[k] is not None and k != "variant_id":
            values[k] = copy.deepcopy(item[k])
    scope = scoped_chunk(row, values, c, {x["span"]: x for x in chunks}, inventory)
    try:
        checked, decisions = validate_fields(values, scope)
        bound = flat(r)
        for d in decisions:
            k = d["field"]
            if d.get("status") in ("unconfirmed", "ambiguous") or d.get("after") is None:
                continue
            if k.startswith("attributes."):
                bound["attributes"][k.split(".", 1)[1]] = d["after"]
            elif k in ATTRIBUTE_FIELDS:
                bound[k] = d["after"]
        r = apply_fields(r, bound)
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    source_role_fix(row, c, r, local_proof(row, c))
    table_fields(c, r)
    validate([r], row["text"])
    return r


def location(row: Record, c: Record, r: Record) -> Record:
    target = row.get("text_locator")
    q = r["quote"]
    if target and q in c["quote"]:
        offset = c["start"] + c["quote"].find(q)
        if row["text"][offset : offset + len(q)] == q:
            r["evidence_locator"] = dict(
                doc_id=target["doc_id"],
                page=target["page"],
                start=target["start"] + offset,
                end=target["start"] + offset + len(q),
                offset_basis=target["offset_basis"],
                quote=q,
            )
    if c.get("table_id"):
        r["table_row_uid"] = row_uid(row, c)
    return r


def matching(r: Record, s: Record) -> bool:
    return (
        r.get("relation") == s.get("relation")
        and resource_same(r["resource"], s["resource"])
        and work_agrees(r["work"]["name"], s["work"]["name"])
        and r.get("variant_id") == s.get("variant_id")
        and all(
            r["resource"].get(k) is None
            or s["resource"].get(k) is None
            or r["resource"][k] == s["resource"][k]
            for k in ("grade", "count", "quantity", "unit", "per_quantity", "per_unit")
        )
    )


def merge_confirmed(current: Record, recovered: Record) -> Record:
    """Do not overwrite a populated attribute just because recovery omitted it."""
    out = copy.deepcopy(current)
    for field in RESOURCE_FIELDS:
        if out["resource"].get(field) is None and recovered["resource"].get(field) is not None:
            out["resource"][field] = recovered["resource"][field]
    for field in ("quantity", "unit"):
        if out["work"].get(field) is None and recovered["work"].get(field) is not None:
            out["work"][field] = recovered["work"][field]
    for k, val in recovered["work"].get("attributes", {}).items():
        out["work"]["attributes"].setdefault(k, val)
    if out.get("conditions") is None:
        out["conditions"] = recovered.get("conditions")
    return out


def source_attributes(row: Record, chunks: list[Record], result: Record) -> Record:
    """Use independently confirmed field corrections, retain other verified
    specialized norm/table attributes rather than reapplying a generic filter.
    """
    out = copy.deepcopy(result)
    by_span = {c["span"]: c for c in chunks}
    audit = []
    for i, r in enumerate(out["relations"]):
        c = owner(row, chunks, r)
        if not c or c.get("v195_norm"):
            continue
        item = flat(r)
        scope = scoped_chunk(row, item, c, by_span, out.get("inventory"))
        if c.get("v1912_antecedent"):
            scope["condition_context"] = list(
                dict.fromkeys([*scope.get("condition_context", []), c["v1912_antecedent"]["quote"]])
            )
        checked, decisions = validate_fields(item, scope)
        updated = copy.deepcopy(item)
        for dec in decisions:
            field = dec["field"]
            val = dec.get("after")
            if val is None or dec.get("status") in {"ambiguous", "unconfirmed"}:
                continue
            # For previously accepted model edges, fill only independently
            # supported local gaps, not replace specialized existing values.
            if not r.get("v1912_recovered"):
                if dec.get("before") is not None or dec.get("status") != "source_added":
                    continue
                if field not in {"grade", "count", "quantity", "unit", "per_quantity", "per_unit"}:
                    continue
                if c["kind"] not in {
                    "equipment",
                    "materials",
                    "material",
                    "materials_per_m3",
                    "labor_graph",
                    "labor_norm",
                }:
                    continue
                if (
                    field in {"quantity", "unit", "per_quantity", "per_unit"}
                    and c["kind"] in {"labor_graph", "labor_norm"}
                    and r["resource"]["type"] != "norm"
                ):
                    continue
            if field in {"work_quantity", "work_unit"} and c["kind"] in {
                "labor_norm",
                "work_volume",
            }:
                continue
            if (
                field == "count"
                and item["type"] == "labor"
                and re.search(r"\b[КK]\s*[-–]\s*\d", c["quote"])
                and not re.search(r"\d\s*чел", c["quote"], re.I)
            ):
                continue
            if field.startswith("attributes."):
                updated["attributes"][field.split(".", 1)[1]] = val
            elif field in ATTRIBUTE_FIELDS:
                updated[field] = val
        fixed = apply_fields(r, updated)
        try:
            validate([fixed], row["text"])
        except (ValueError, TypeError, KeyError):
            continue
        if fixed != r:
            audit.append(dict(index=i, before=r, after=fixed, decisions=decisions))
            out["relations"][i] = fixed
    out["v1912_source_attribute_audit"] = audit
    return out


def restore_roles(
    v: RuntimeNamespace,
    row: Record,
    chunks: list[Record],
    out: Record,
    attempts: Sequence[Record],
    audit: list[Record],
) -> Record:
    """Independent row-role proof, not another model call or B3 prediction.

    Shared structural readers prove actual columns and explicit predicates.
    Prose frames without a typed predicate require an observed resource in the
    model inventory; broad heading-only guesses never count as local proof.
    """
    from nir_project._engine.operation_scope import derived
    from nir_project._engine.operation_scope import normalize as normalize_19_2
    from nir_project._engine.resource_roles import occupational_edges
    from nir_project._engine.role_recovery import source_role_fix
    from nir_project._engine.table_frames import (
        equipment_edges,
        geometry_edges,
        material_name,
        number,
        open_edges,
        open_rows,
        qcontrol,
        specific_prose,
    )

    pool = entity_pool(out, attempts)
    proposals = []
    main = v.main_context(row)
    structural = geometry_edges(row)
    for raw in open_rows(row):
        fs = open_edges(row, raw)
        if fs:
            structural.append((raw["quote"], fs, raw["kind"]))
    for c in chunks:
        if c.get("v195_norm") or c["kind"] == "non_assertion" or NEG.search(c["quote"]):
            continue
        d = c.get("content")
        cells = d.get("cells", {}) if isinstance(d, dict) else {}
        missing = set(d.get("incomplete_columns", [])) if isinstance(d, dict) else set()
        frames = [f for quote, fs, _ in structural if quote == c["quote"] for f in fs]
        if c["kind"] == "quality_control":
            frames += [f for _, fs, _ in qcontrol(row, [c]) for f in fs]
        if (
            c["kind"] == "equipment"
            and not {"equipment", "purpose"} & missing
            and cells.get("purpose")
            and cells.get("equipment")
        ):
            count = number(cells.get("quantity")) if "quantity" not in missing else None
            frames += equipment_edges(
                cells, c["quote"], int(count) if count and count.is_integer() else None
            )
        if (
            c["kind"] in ("materials", "materials_per_m3", "material")
            and cells.get("material")
            and "material" not in missing
        ):
            work = scoped_work(v, row, c)
            if work:
                label, _ = material_name(cells["material"])
                r = edge(work, label, "material", c["quote"])
                if "quantity" not in missing:
                    r["resource"]["quantity"] = number(cells.get("quantity"))
                if "unit" not in missing and r["resource"]["quantity"] is not None:
                    from nir_project.core.normalization import normalize_unit

                    r["resource"]["unit"] = normalize_unit(cells.get("unit"))
                if d is not None and d.get("base_quantity") and d.get("base_unit"):
                    r["resource"].update(per_quantity=d["base_quantity"], per_unit=d["base_unit"])
                    r["work"].update(quantity=d["base_quantity"], unit=d["base_unit"])
                frames.append(r)
        if c["kind"] == "prose":
            frames += (specific_prose(c["quote"]) or []) + occupational_edges(row, c)
            local = local_proof(row, c)
            for f in local:
                if any(
                    e.get("span") == c["span"] and resource_same(e, f["resource"])
                    for e in pool["resources"]
                ):
                    frames.append(f)
        # Restore v19.2's explicitly grounded row-role derivations.
        for w, n, t in derived(c, main):
            frames.append(edge(w, n, t, c["quote"]))
        ctx = c.get("v1912_continuation")
        if ctx:
            for n in ctx["inherited_tools"]:
                if n != "вручную":
                    frames.append(edge(ctx["canonical"], n, "equipment", c["quote"]))
        for f in frames:
            if f and not source_exclusion(f, c) and not object_not_resource(f, c):
                proposals.append((c, f))
    # Match the entire graph, preserving explicitly distinct alternatives.
    for c, f in proposals:
        existing = [
            (i, r)
            for i, r in enumerate(out["relations"])
            if owner(row, chunks, r) is c
            and resource_same(r["resource"], f["resource"])
            and r.get("variant_id") == f.get("variant_id")
        ]
        if any(work_agrees(r["work"]["name"], f["work"]["name"]) for _, r in existing):
            continue
        try:
            location(row, c, f)
            source_role_fix(row, c, f, local_proof(row, c))
            normalize_19_2(f, c, main)
            validate([f], row["text"])
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        # When a table contains a unique governing operation, replace a
        # mis-scoped existing edge rather than add a competing alias.
        if (
            existing
            and c["kind"] != "prose"
            and len(existing) == 1
            and not existing[0][1].get("alternative_logic")
        ):
            i, old = existing[0]
            if old.get("variant_id"):
                continue
            # A different canonical spelling is not evidence that the final
            # model edge was wrong. Replace only a positively mis-scoped role.
            if c["kind"] == "quality_control":
                if re.search(r"контрол|провер|измер|осмотр|вывер", old["work"]["name"], re.I):
                    continue
            elif not c.get("v199_source_layout") or source_support(old["work"], "work", c):
                continue
            out["relations"][i] = f
            audit.append(dict(action="correct_local_operation", before=old, after=f))
        elif not existing:
            f["v1912_recovered"] = True
            out["relations"].append(f)
            audit.append(dict(action="explicit_row_role", span=c["span"], relation=f))
    return out


def stage_loss_audit(stages: Record) -> list[Record]:
    """Record all removed relation identities between available snapshots.
    Counts are diagnostic, not scores; evaluator is only in replay/reporting.
    """
    order = (
        "primary",
        "recovery",
        "review",
        "targeted_attributes",
        "relation_quality",
        "scope_final",
        "v193_final",
        "v1912_input",
        "v1912_recovery",
        "v1912_source_attributes",
    )
    previous = None
    ledger = []

    def key(r: Record) -> tuple[Any | None, Any, Any, Any, Any | None]:
        return (
            r.get("table_row_uid") or r.get("quote"),
            r.get("work", {}).get("name"),
            r.get("resource", {}).get("name"),
            r.get("resource", {}).get("type"),
            r.get("variant_id"),
        )

    for stage in order:
        if stage not in stages or not isinstance(stages[stage], list):
            continue
        now = {key(r): r for r in stages[stage] if isinstance(r, dict)}
        if previous is not None:
            old_name, old = previous
            ledger.append(
                dict(
                    from_stage=old_name,
                    to_stage=stage,
                    removed=[old[k] for k in old.keys() - now.keys()],
                    added=[now[k] for k in now.keys() - old.keys()],
                    changed=[
                        dict(before=old[k], after=now[k])
                        for k in old.keys() & now.keys()
                        if old[k] != now[k]
                    ],
                )
            )
        previous = (stage, now)
    return ledger


def reconcile(
    v: RuntimeNamespace,
    row: Record,
    result: Record,
    attempts: Sequence[Record] = (),
    method: str = "B2",
) -> Record:
    if result is None or method == "B3":
        return result
    row = v.method_input(row)
    chunks = v.segments(row)
    out = copy.deepcopy(result)
    stages = out.setdefault("stage_predictions", {})
    stages["v1912_input"] = copy.deepcopy(out.get("relations", []))
    audit = []
    by_span = {c["span"]: c for c in chunks}
    # Reconsider every model stage before final attributes, including relations
    # removed by Quality, Scope or Evidence. Only positively verified pairs.
    proposals = list(model_proposals(out, attempts, chunks)) + list(
        unlinked_proposals(v, row, chunks, out, attempts)
    )
    for stage in (
        "before_attribute_validation",
        "primary",
        "recovery",
        "review",
        "targeted_attributes",
        "relation_quality",
        "scope_final",
        "v193_final",
    ):
        for rel in stages.get(stage, []) or []:
            c = owner(row, chunks, rel)
            if c:
                item = flat(rel)
                item.update(span=c["span"], variant_id=rel.get("variant_id"))
                proposals.append((stage, item, rel))
    # Maintain a set of candidate evidence to avoid repeating the same parser.
    seen = set()
    norm_candidates = []
    for origin, item, prior in proposals:
        c = by_span.get(item.get("span"))
        if not c:
            continue
        supported = local_pair(v, row, c, item)
        if not supported:
            audit.append(
                dict(
                    action="not_recovered",
                    origin=origin,
                    span=c["span"],
                    work=item.get("work"),
                    resource=item.get("name"),
                    reason="no_unique_positive_pair_evidence",
                )
            )
            continue
        mark = json.dumps(supported, sort_keys=True, ensure_ascii=False, default=str)
        if mark in seen:
            continue
        seen.add(mark)
        if c.get("v195_norm"):
            # Norm repair consumes source-verified model pairs via stage data.
            norm_candidates.append((c, supported))
            continue
        # Explicit alternatives are never manufactured by a guessed ID.
        if supported.get("variant_id") and not prior:
            continue
        # Catalog rows contain one literal resource, regardless of paraphrase,
        # brand placement or OCR spelling. Do not recover a competing alias
        # as another requirement. Keep distinct variants and norm components.
        if c["kind"] in {"material", "materials", "materials_per_m3", "equipment"}:
            cell_type = "equipment" if c["kind"] == "equipment" else "material"
            if supported["type"] == cell_type and any(
                owner(row, chunks, r) is c and r["resource"]["type"] == cell_type
                for r in out["relations"]
            ):
                continue
        if (
            c["kind"] in {"labor_norm", "labor_graph"}
            and supported["type"] == "norm"
            and any(
                owner(row, chunks, r) is c and r["resource"]["type"] == "norm"
                for r in out["relations"]
            )
        ):
            # Multiple explicitly different components already remain in
            # Primary/Review; a recovered alias cannot establish another.
            continue
        exists = [
            (i, r)
            for i, r in enumerate(out["relations"])
            if owner(row, chunks, r) is c
            and resource_same(
                r["resource"],
                {
                    "name": supported["name"],
                    "type": supported["type"],
                    "grade": supported.get("grade"),
                },
            )
            and work_agrees(r["work"]["name"], supported["work"])
            and r.get("variant_id") == supported.get("variant_id")
        ]
        if exists and not prior:
            continue
        try:
            parsed = v.parse(
                row,
                {
                    "raw": json.dumps({"items": [supported]}, ensure_ascii=False),
                    "finish_reason": "stop",
                },
                method,
            )
            rec = parsed.get("relations", []) or [
                materialize(row, c, supported, chunks, out.get("inventory"))
            ]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            audit.append(
                dict(
                    action="rejected_materialization",
                    origin=origin,
                    span=c["span"],
                    reason=str(exc),
                )
            )
            continue
        for new in rec:
            if source_exclusion(new, c) or object_not_resource(new, c):
                continue
            table_fields(c, new)
            if prior and matching(new, prior):
                # An accepted earlier relation retains already verified fields.
                # Generic parser re-entry must not reintroduce work volume or
                # performer identifiers as counts.
                new = copy.deepcopy(prior)
                new["work"] = copy.deepcopy(prior["work"])
                new["resource"] = copy.deepcopy(prior["resource"])
            location(row, c, new)
            matches = [(i, r) for i, r in exists if matching(r, new)]
            if matches:
                # The final relation already passed specialized checks. Only
                # independently verified source fields may fill gaps later.
                continue
            if exists:
                # A conflict is not proof of an extra relationship.
                continue
            if any(
                owner(row, chunks, r) is c
                and r["resource"]["type"] == new["resource"]["type"]
                and (
                    same_entity(r["resource"]["name"], new["resource"]["name"])
                    or same_entity(
                        r["resource"].get("original_name"), new["resource"].get("original_name")
                    )
                )
                and (
                    r["resource"].get("grade") in (None, new["resource"].get("grade"))
                    or new["resource"].get("grade") is None
                )
                for r in out["relations"]
            ):
                continue
            if c["kind"] in {"labor_norm", "work_volume"}:
                from nir_project._engine.measure_scope import repair as measure_repair

                item = flat(new)
                changes, _ = measure_repair(item, c)
                for k, val in changes.items():
                    if k in {"work_quantity", "work_unit"}:
                        item[k] = val
                new = apply_fields(new, item)
            if (
                new["resource"]["type"] == "labor"
                and re.search(r"\b[КK]\s*[-–]\s*\d", c["quote"])
                and not re.search(r"\d\s*чел", c["quote"], re.I)
            ):
                new["resource"]["count"] = None
            new["v1912_recovered"] = True
            validate([new], row["text"])
            out["relations"].append(new)
            audit.append(dict(action="recovered", span=c["span"], origin=origin, relation=new))
    # Feed raw-ID norm proposals into the same selected-column implementation.
    if norm_candidates:
        inv = copy.deepcopy(stages.get("inventory", {}))
        for k in ("works", "resources", "links"):
            inv.setdefault(k, [])
        for n, (c, item) in enumerate(norm_candidates):
            wid, rid = f"v1912w{n}", f"v1912r{n}"
            inv["works"].append(dict(id=wid, span=c["span"], name=item["work"]))
            inv["resources"].append(
                dict(id=rid, span=c["span"], name=item["name"], type=item["type"])
            )
            inv["links"].append(dict(work_id=wid, resource_id=rid))
        stages["inventory"] = inv
        out = norm_repair(row, chunks, out, attempts)
    # A verified selected consumption cell is direct positive documentary
    # evidence even when the model missed the inventory link completely.
    # Empty/unresolved columns can never create a relation.
    from nir_project._engine.model_repair import norm_scope
    from nir_project._engine.norm_geometry import norm_relation

    for c in chunks:
        d = c.get("v195_norm", {})
        if d.get("status") != "verified" or any(
            owner(row, chunks, r) is c for r in out["relations"]
        ):
            continue
        candidate = norm_relation(c)
        if not candidate:
            continue
        candidate["work"]["name"] = norm_scope(d["work_name"], d)
        candidate["work"]["attributes"].update(d.get("work_attributes", {}))
        location(row, c, candidate)
        validate([candidate], row["text"])
        candidate["v1912_recovered"] = True
        out["relations"].append(candidate)
        audit.append(dict(action="verified_selected_norm_row", span=c["span"], relation=candidate))
    out = restore_roles(v, row, chunks, out, attempts, audit)
    # Normalize and deduplicate on stable evidence, retaining alternative
    # membership and every distinct measurement/resource specification.
    seen_signatures: set[tuple[object, ...]] = set()
    final: list[Record] = []
    from nir_project._engine.source_measures import fix as fix_measure

    index_map = {}
    for old_index, r in enumerate(out["relations"]):
        c = owner(row, chunks, r)
        before = copy.deepcopy(r)
        if c:
            r = fix_measure(row, c, r)
            location(row, c, r)
            if not c.get("v195_norm"):
                # v19.2 row/role normalization applies to every source-owned
                # relationship, not only the newly recovered tail.
                from nir_project._engine.operation_scope import normalize as normalize_19_2
                from nir_project._engine.relation_quality import row_operation

                local = row_operation(c) if c["kind"] in ("labor_norm", "labor_graph") else None
                if local and r["resource"]["type"] in ("labor", "norm") and not r.get("variant_id"):
                    from nir_project._engine.operation_scope import operation_name

                    operation_candidate = operation_name(local)
                    if not operation_candidate.lower().startswith("то же") and (
                        work_agrees(r["work"]["name"], operation_candidate)
                        or match_words(r["work"]["name"], operation_candidate)
                    ):
                        rename_work(r, operation_candidate)
                if not (r.get("variant_id") or r.get("alternative_logic")):
                    normalize_19_2(r, c, v.main_context(row))
                ctx = c.get("v1912_continuation")
                if ctx and continuation_support(r["work"], "work", c):
                    rename_work(r, ctx["canonical"])
                else:
                    rename_work(r, canonical_work(r["work"]["name"]))
                if not (r.get("variant_id") or r.get("alternative_logic")) and (
                    r.get("v1912_recovered") or c["kind"] in ("materials", "equipment")
                ):
                    name = identity_label(r, c)
                    r["resource"]["name"] = name
                    if "canonical_name" in r["resource"]:
                        r["resource"]["canonical_name"] = name
        sig = relation_signature(r)
        if sig in seen_signatures and not (r.get("variant_id") or r.get("alternative_logic")):
            audit.append(dict(action="duplicate", relation=r))
            continue
        seen_signatures.add(sig)
        index_map[old_index] = len(final)
        if r != before:
            audit.append(dict(action="normalization", before=before, after=r))
        final.append(r)

    # Preserve Boolean expression references when a preceding unrelated
    # relation was deduplicated. Protected alternatives were not removed.
    def remap(node: Record) -> None:
        if isinstance(node, dict):
            for k, val in list(node.items()):
                if k == "relation_index" and isinstance(val, int):
                    node[k] = index_map[val]
                elif k == "relation_indices" and isinstance(val, list):
                    node[k] = [index_map[i] for i in val]
                else:
                    remap(val)
        elif isinstance(node, list):
            for child in node:
                remap(child)

    if out.get("alternative_expressions"):
        try:
            remap(out["alternative_expressions"])
        except KeyError:
            # Preserve the input graph rather than corrupt a Boolean group.
            out = copy.deepcopy(result)
            out["v1912_recovery_audit"] = [dict(action="rollback_invalid_alternative_indices")]
            return out
    validate(final, row["text"])
    out["relations"] = final
    out["v1912_recovery_audit"] = audit
    out.setdefault("stage_predictions", {})["v1912_recovery"] = copy.deepcopy(final)
    out = source_attributes(row, chunks, out)
    if out["relations"] and out.get("status") in {"empty", "failed", "invalid_response"}:
        out["status"] = "partial"
        out["valid_empty"] = False
    out["stage_predictions"]["v1912_source_attributes"] = copy.deepcopy(out["relations"])
    out["v1912_stage_deltas"] = stage_loss_audit(out["stage_predictions"])
    return out
