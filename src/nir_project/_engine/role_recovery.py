"""Model-link reconciliation against source roles and tables, never baseline predictions.

The inherited source grammar is used only to validate individually proposed
model edges. No reading of annotations, evaluator, split identities or B3 outputs.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from nir_project._engine.contracts import RelationProposal, RuntimeNamespace
from nir_project._engine.model_repair import source_support, table_fields, verified_work
from nir_project._engine.norm_geometry import crew_scope, match_words, same_entity
from nir_project._engine.norm_recovery import inventory_pairs, raw_inventory_pairs, unique_owner
from nir_project._engine.operation_frames import (
    clause,
    edge,
    family,
    grade_roles,
    period,
    resource_match,
    tool_names,
)
from nir_project.baseline.gateway import Sender
from nir_project.core.normalization import name_form, normalize_unit
from nir_project.core.response_json import decode_response
from nir_project.core.schema import validate
from nir_project.data_io import Record

GRADE = re.compile(r"\s+(\d+)\s*(?:-?(?:го|й)\s*)?разряд\w*$", re.I)
ROLE_ID = re.compile(r"\s*(?:№|no\.?)\s*\d+$", re.I)
ROSTER = re.compile(
    r"([а-яё-]+)\s+(\d+)\s*(?:-го\s*)?разряд\w*\s*[-–—]\s*(\d+)(?:\s*чел\.?)?", re.I
)
CAPACITY = re.compile(
    r"\b(?:вместимостью|емкостью|ёмкостью)\s+(\d+(?:[,.]\d+)?)\s*(м[3³]|л)\b", re.I
)
ACTION_OBJECT = {
    "доставка": r"доставк\w*|доставля\w*",
    "подача": r"пода[её]т\w*|подают|подач\w*",
    "выгрузка": r"выгружа\w*|выгрузк\w*",
    "установка": r"устанавлива\w*|установк\w*",
    "строповка": r"строп\w*",
    "расстроповка": r"расстроп\w*",
    "контроль": r"провер\w*|контрол\w*",
    "регулировка": r"регулир\w*",
    "прием": r"принима\w*|прием\w*",
    "опускание": r"опуска\w*|опускан\w*",
}
FIELDS = ("grade", "count", "quantity", "unit", "per_quantity", "per_unit")


def label(r: Record) -> tuple[str, Any | None | int]:
    n = name_form(r.get("name") or "")
    g = GRADE.search(n)
    return GRADE.sub("", ROLE_ID.sub("", n)), r.get("grade") if r.get("grade") is not None else int(
        g[1]
    ) if g else None


def resource_same(a: Record, b: Record) -> bool:
    if a.get("type") != b.get("type") or not a.get("name") or not b.get("name"):
        return False
    if a["type"] == "labor":
        an, ag = label(a)
        bn, bg = label(b)
        return bool(same_entity(an, bn) and (ag is None or bg is None or ag == bg))
    return resource_match(a, b)


def raw_named(attempts: Sequence[Record]) -> Iterator[tuple[dict[str, str], Record, Any | None]]:
    """Standalone explicit Primary/Review pairs only; no ID guessing."""
    for attempt in attempts:
        phase = str(attempt.get("phase", ""))
        if not phase.startswith(("primary", "review")):
            continue
        try:
            body, _ = decode_response(attempt)
            items = body.get("items" if phase.startswith("primary") else "add", [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                work, res = item.get("work"), item.get("name")
                if (
                    isinstance(work, str)
                    and isinstance(res, str)
                    and item.get("type") in ("labor", "equipment", "material", "norm")
                ):
                    yield (
                        {"name": work},
                        {"name": res, "type": item["type"], "grade": item.get("grade")},
                        item.get("span"),
                    )
        except (ValueError, KeyError, TypeError, AttributeError):
            continue


def primary_conditions(
    attempts: Sequence[Record],
) -> Iterator[tuple[Record, Record, int | None, str]]:
    """Recover literal conditions from a named Primary item or uniquely
    paired raw Inventory batch. Do not mix local IDs between batches."""
    inventories = defaultdict(list)
    parsed = []
    for a in attempts:
        phase = str(a.get("phase", ""))
        if not phase.startswith(("inventory_rows_", "primary_rows_")):
            continue
        try:
            body, _ = decode_response(a)
        except (ValueError, TypeError, KeyError):
            continue
        if phase.startswith("inventory_rows_"):
            suffix = phase.removeprefix("inventory_rows_")
            if all(isinstance(body.get(k), list) for k in ("works", "resources", "links")):
                inventories[suffix].append(body)
        else:
            parsed.append((phase.removeprefix("primary_rows_"), body))
    for suffix, body in parsed:
        for i in body.get("items") or []:
            if not isinstance(i, dict) or not isinstance(i.get("conditions"), str):
                continue
            value = i["conditions"].strip()
            if not value:
                continue
            if isinstance(i.get("work"), str) and isinstance(i.get("name"), str):
                yield (
                    {"name": i["work"]},
                    {"name": i["name"], "type": i.get("type")},
                    i.get("span"),
                    value,
                )
                continue
            matching = []
            for inv in inventories.get(suffix, []):
                works = [
                    w
                    for w in inv["works"]
                    if isinstance(w, dict) and w.get("id") == i.get("work_id")
                ]
                resources = [
                    r
                    for r in inv["resources"]
                    if isinstance(r, dict) and r.get("id") == i.get("resource_id")
                ]
                if (
                    len(works) == len(resources) == 1
                    and resources[0].get("span") == i.get("span")
                    and works[0].get("span") in (None, i.get("span"))
                ):
                    matching.append((works[0], resources[0]))
            identities = {(w.get("name"), r.get("name"), r.get("type")) for w, r in matching}
            if len(identities) == 1:
                yield *matching[0], i.get("span"), value


def restore_condition(
    r: Record, c: Record, claims: Sequence[tuple[Record, Record, int | None, str]]
) -> None:
    if r.get("conditions") or c["kind"] not in ("prose", "quality_control"):
        return
    q = name_form(c["quote"])
    valid = []
    for w, res, sp, value in claims:
        if (
            str(sp) != str(c["span"])
            or not resource_same(res, r["resource"])
            or not operation_match(w["name"], r["work"]["name"])
        ):
            continue
        n = name_form(value)
        # Literal modal, temporal or conditional evidence, not an arbitrary
        # model label or a parent heading. Exact substring only.
        if n in q and re.match(
            r"(?:при |после |до |только |в случае |в процессе |необходимо |"
            r"должен |должна |должны |в течение |по сигналу)",
            n,
        ):
            valid.append(n)
    if len(set(valid)) == 1:
        r["conditions"] = valid[0]
        r["v1911_condition_source"] = {"quote": c["quote"], "origin": "raw_primary_literal"}


def candidates(
    chunks: list[Record], result: Record, attempts: Sequence[Record]
) -> Iterator[RelationProposal]:
    stages = result.get("stage_predictions") or {}
    for origin, rels in [
        ("final", result.get("relations", [])),
        *[(k, stages.get(k, [])) for k in ("review", "primary", "recovery")],
    ]:
        if not isinstance(rels, list):
            continue
        for r in rels:
            if (
                not isinstance(r, dict)
                or not isinstance(r.get("work"), dict)
                or not isinstance(r.get("resource"), dict)
            ):
                continue
            c = unique_owner(chunks, r.get("quote"))
            if c is not None:
                yield origin, r["work"], r["resource"], c["span"], r
    for origin, pairs in (
        ("inventory_link", inventory_pairs(stages.get("inventory") or {})),
        ("raw_inventory_link", raw_inventory_pairs(attempts)),
        ("raw_named", raw_named(attempts)),
    ):
        for w, r, sp in pairs:
            yield origin, w, r, sp, None


def source_provenance(c: Record, origin: str, w: Record, res: Record) -> Record:
    return {
        "span": c["span"],
        "stage": origin,
        "model_work": w.get("name"),
        "model_resource": res.get("name"),
        "source_quote": c["quote"],
    }


def candidate_relation(
    w: Record, res: Record, c: Record, origin: str, previous: Record | None = None
) -> Record:
    if previous:
        r = copy.deepcopy(previous)
    else:
        r = edge(w["name"], res["name"], res["type"], c["quote"])
    r["v1911_model_evidence"] = source_provenance(c, origin, w, res)
    return r


def update_name(entity: Record, name: str) -> None:
    entity["name"] = name
    if "canonical_name" in entity:
        entity["canonical_name"] = name


def roster(row: Record, c: Record, proposals: Sequence[RelationProposal]) -> list[Record] | None:
    scope = crew_scope(row)
    q = c["quote"]
    matches = list(ROSTER.finditer(q))
    if not scope or not matches or ROSTER.sub("", q).strip(" .;,"):
        return None
    by_role = defaultdict(list)
    for m in matches:
        by_role[name_form(m[1])].append((int(m[2]), int(m[3])))
    output = []
    for role, entries in by_role.items():
        for g, n in entries:
            hit = next(
                (
                    (o, w, res, prev)
                    for o, w, res, sp, prev in proposals
                    if str(sp) == str(c["span"])
                    and res.get("type") == "labor"
                    and label(res)[0] == role
                    and label(res)[1] in (None, g)
                    and (
                        label(res)[1] is not None
                        or len(entries) == 1
                        or any(
                            rr.get("type") == "labor" and label(rr) == (role, g)
                            for _, _, rr, ss, _ in proposals
                            if str(ss) == str(c["span"])
                        )
                    )
                    and (
                        same_entity(w.get("name"), scope)
                        or re.match(r"кладк|возведен|строительств", name_form(w.get("name") or ""))
                    )
                ),
                None,
            )
            if hit:
                o, w, res, prev = hit
                fixed = edge(scope, role, "labor", q, grade=g, count=n)
                fixed["v1911_model_evidence"] = source_provenance(c, o, w, res)
                output.append(fixed)
    return output or None


def catalog(
    row: Record, c: Record, proposals: Sequence[RelationProposal], chunks: list[Record]
) -> Record | None:
    """Exact characteristic/model and role cells prove one catalogue variant."""
    if c["kind"] != "equipment" or not isinstance(c.get("content"), dict):
        return None
    cells = c["content"].get("cells", {})
    missing = c["content"].get("incomplete_columns", [])
    required = ("characteristics", "model", "quantity", "variant_code")
    if any(not cells.get(k) or k in missing for k in required):
        return None
    if not re.fullmatch(r"[1-9]\d*", cells["quantity"].strip()):
        return None
    if not re.search(r"вариант|фасет", row.get("context") or "", re.I):
        return None
    char = cells["characteristics"]
    model = cells["model"]
    # Model proposals may attach every option to the first merged row. Only a
    # unique exact characteristic identifies the actual row, not the span ID.
    ambiguous = (
        sum(
            1
            for other in chunks
            if other["kind"] == "equipment"
            and isinstance(other.get("content"), dict)
            and same_entity((other["content"].get("cells") or {}).get("characteristics"), char)
        )
        > 1
    )
    matches = [
        (o, w, res, prev)
        for o, w, res, sp, prev in proposals
        if res.get("type") == "equipment"
        and (
            not ambiguous
            and same_entity(res.get("name"), char)
            or same_entity(res.get("name"), char + " " + model)
        )
        and match_words(w.get("name") or "", row.get("context") or "")
    ]
    if not matches:
        return None
    o, w, res, prev = matches[0]
    m = re.match(
        r"(.+?)\s+(грузопод[ъь][её]мностью|мощностью|вместимостью|длиной|высотой)\s+(.+)",
        char,
        re.I,
    )
    name = (
        m[1].lower() + " " + model + " " + m[2].lower() + " " + m[3]
        if m
        else char.lower() + " " + model
    )
    fixed = edge(
        w["name"],
        name,
        "equipment",
        c["quote"],
        count=int(cells["quantity"]),
        variant="catalog-" + cells["variant_code"],
    )
    fixed["v1911_model_evidence"] = source_provenance(c, o, w, res)
    fixed["v1911_verified_cells"] = copy.deepcopy(cells)
    return fixed


def local_proof(row: Record, c: Record) -> list[Record]:
    if c["kind"] != "prose":
        return []
    # Only the existing local source grammar, not any B3 prediction or
    # generated result, serves as positive role evidence.
    _, frames = clause(dict(row, text=c["quote"]))
    return frames


def operation_match(a: str, b: str) -> bool:
    if same_entity(a, b):
        return True
    fa, fb = family(a), family(b)
    if fa != fb or fa == "кладка":
        return False
    # Require shared literal object; avoid matching different control tasks.
    x = name_form(a).split(maxsplit=1)
    y = name_form(b).split(maxsplit=1)
    return len(x) == len(y) == 2 and (
        same_entity(x[1], y[1]) or (match_words(y[1], x[1]) and len(y[1].split()) >= 1)
    )


def positive_control(r: Record, c: Record) -> None:
    if c["kind"] != "quality_control":
        return
    content = c["content"]
    cells = content.get("cells", {})
    missing = content.get("incomplete_columns", [])
    col = {"equipment": "method_and_tools", "labor": "performers"}.get(r["resource"]["type"])
    if (
        not col
        or col in missing
        or not cells.get(col)
        or not re.search(r"контрол|провер|измер|осмотр", r["work"]["name"], re.I)
    ):
        return
    if not match_words(r["resource"]["name"], cells[col]):
        return
    if cells.get("period") and "period" not in missing:
        r["conditions"] = period(cells["period"])
        r["v1911_period_source"] = cells["period"]


def equipment_measure(r: Record, c: Record) -> None:
    if c["kind"] != "equipment" or r["resource"]["type"] != "equipment":
        return
    content = c.get("content") or {}
    cells = content.get("cells", {})
    missing = content.get("incomplete_columns", [])
    if any(k in missing or not cells.get(k) for k in ("equipment", "unit", "quantity")):
        return
    res = r["resource"]
    if not same_entity(res["name"], cells["equipment"]):
        return
    unit = normalize_unit(cells["unit"])
    if not re.fullmatch(r"\d+(?:[,.]\d+)?", cells["quantity"].strip()):
        return
    value = float(cells["quantity"].replace(",", "."))
    # Pieces already use count. Other enumerated units describe the amount
    # (e.g. pairs or sets), not the number of individual items.
    if name_form(unit or "") in ("пар", "пара", "пары", "компл", "компл.", "комплект"):
        res["quantity"], res["unit"], res["count"] = value, unit, None
        r["v1911_verified_measure"] = {"unit": cells["unit"], "quantity": cells["quantity"]}


def source_role_fix(row: Record, c: Record, r: Record, frames: list[Record]) -> Record:
    res = r["resource"]
    q = c["quote"]
    w = r["work"]["name"]
    # Inline grades and numbered role are attributes, never entity labels.
    if res["type"] == "labor":
        rn, g = label(res)
        roles = grade_roles(q, row.get("context") or "")
        verified = [
            grade for name, grade, _ in roles if same_entity(rn, name) and g in (None, grade)
        ]
        if len(set(verified)) == 1:
            update_name(res, rn)
            if verified[0] is not None:
                res["grade"] = verified[0]
    # Source syntax establishes capacity, not consumed amount.
    if res["type"] == "equipment":
        tools = [
            name
            for name, _, _ in tool_names(q)
            if resource_same(res, {"name": name, "type": "equipment"})
        ]
        # resource_match deliberately rejects differing digits; match the
        # model label to the literal tool prefix when capacity is appended.
        for name, _, _ in tool_names(q):
            cap = CAPACITY.search(name)
            if cap and same_entity(res["name"], name[: cap.start()].strip()):
                tools.append(name)
        if len(set(tools)) == 1:
            full = tools[0]
            cap = CAPACITY.search(full)
            if cap:
                update_name(res, full)
                value = float(cap[1].replace(",", "."))
                if res.get("quantity") == value and normalize_unit(
                    res.get("unit")
                ) == normalize_unit(cap[2]):
                    res["quantity"] = res["unit"] = None
    # Recover an explicit, local condition; do not copy broad parent policy.
    hits = [
        f
        for f in frames
        if resource_same(res, f["resource"]) and operation_match(w, f["work"]["name"])
    ]
    if len(hits) == 1:
        f = hits[0]
        if f.get("conditions") and not r.get("conditions"):
            r["conditions"] = f["conditions"]
        if res["type"] == "labor" and res.get("grade") is None:
            res["grade"] = f["resource"].get("grade")
        if (
            res.get("count") == 1
            and f["resource"].get("count") is None
            and not re.search(r"\b(?:один|одна|1\s|количеств)", q, re.I)
        ):
            res["count"] = None
    positive_control(r, c)
    table_fields(c, r)
    equipment_measure(r, c)
    return r


def object_not_resource(r: Record, c: Record) -> bool:
    """Reject clear cargo/patient edges, not materials consumed by masonry."""
    if c["kind"] != "prose":
        return False
    w = name_form(r["work"]["name"])
    res = r["resource"]
    n = name_form(res["name"])
    fam = family(w)
    if fam not in ACTION_OBJECT:
        # Distinguish nominal acceptance/placement from parent installation.
        if re.match(r"при[её]м\b", w):
            fam = "прием"
        elif w.startswith("опускан"):
            fam = "опускание"
        else:
            return False
    if not re.search(ACTION_OBJECT[fam], c["quote"], re.I):
        return False
    if res["type"] not in ("material", "equipment"):
        return False
    # Incorporation of a permanent material IS a resource requirement, unlike
    # transportation or inspection. Never reject installation materials.
    if res["type"] == "material" and fam not in ("доставка", "подача", "выгрузка", "контроль"):
        return False
    patient = w.split(maxsplit=1)[-1]
    if not (same_entity(n, patient) or (len(n.split()) == 1 and match_words(n, patient))):
        return False
    # Require actual matching object mention. Separate resource use is not
    # ruled out when a second explicit instrumental occurrence exists.
    if not match_words(n, c["quote"]):
        return False
    return not re.search(
        r"(?:с помощью|при помощи|использу\w*|применя\w*)\s+[^.;]{0,40}" + re.escape(n),
        name_form(c["quote"]),
    )


def professional_role(
    row: Record, c: Record, proposals: Sequence[RelationProposal]
) -> list[Record]:
    """Profession/grade from an explicitly scoped labor-action heading.
    Positive relation still requires a model-proposed pair.
    """
    context = row.get("context") or ""
    if c["kind"] != "prose" or not re.search(r"Трудовые действия\s*$", context, re.I):
        return []
    roles = list(
        re.finditer(
            r"ЕКС\s*[-–—]\s*([А-ЯЁа-яё-]+)\s+(\d+)\s*[-–]?(?:го|й)?\s*разряд\w*", context, re.I
        )
    )
    if len(roles) != 1:
        return []
    role, grade = name_form(roles[0][1]), int(roles[0][2])
    output = []
    for o, w, res, sp, prev in proposals:
        if str(sp) != str(c["span"]) or res.get("type") != "labor" or label(res)[0] != role:
            continue
        name = w.get("name") or ""
        if not (same_entity(name, c["quote"]) or match_words(name, c["quote"])):
            continue
        fixed = candidate_relation(w, res, c, o, prev)
        update_name(fixed["resource"], role)
        fixed["resource"]["grade"] = grade
        fixed["v1911_professional_scope"] = {"role": role, "grade": grade, "heading": roles[0][0]}
        output.append(fixed)
        break
    return output


def fingerprint(r: Record) -> str:
    return json.dumps(
        [
            r["work"]["name"],
            r["work"]["attributes"],
            r["work"].get("quantity"),
            r["work"].get("unit"),
            r["relation"],
            r["resource"]["name"],
            *[r["resource"].get(k) for k in FIELDS],
            r.get("conditions"),
            r.get("variant_id"),
        ],
        ensure_ascii=False,
        sort_keys=True,
    )


def repair(
    row: Record, chunks: list[Record], result: Record, attempts: Sequence[Record] = ()
) -> Record:
    if result is None or any(c.get("v195_norm") for c in chunks):
        return result
    out = copy.deepcopy(result)
    proposals = list(candidates(chunks, out, attempts))
    claims = list(primary_conditions(attempts))
    audit = []
    final = []
    for c in chunks:
        owned = [r for r in out.get("relations", []) if unique_owner(chunks, r.get("quote")) is c]
        crew = roster(row, c, proposals)
        if crew:
            final.extend(crew)
            audit.append(
                {"span": c["span"], "kind": "roster", "before": len(owned), "after": len(crew)}
            )
            continue
        cat = catalog(row, c, proposals, chunks)
        if cat:
            final.append(cat)
            audit.append(
                {"span": c["span"], "kind": "catalog_verified", "before": len(owned), "after": 1}
            )
            continue
        frames = local_proof(row, c)
        professional = professional_role(row, c, proposals)
        if professional:
            fixed = professional[0]
            current = [
                r
                for r in owned
                if resource_same(r["resource"], fixed["resource"])
                and operation_match(r["work"]["name"], fixed["work"]["name"])
            ]
            if current:
                owned = [r for r in owned if not any(r is x for x in current)] + [fixed]
            else:
                owned.append(fixed)
            audit.append({"span": c["span"], "kind": "professional_role_scope"})
        for old in owned:
            if object_not_resource(old, c):
                audit.append({"span": c["span"], "kind": "patient_not_resource", "before": old})
                continue
            r = source_role_fix(row, c, copy.deepcopy(old), frames)
            restore_condition(r, c, claims)
            if r != old:
                audit.append({"span": c["span"], "kind": "source_fields", "before": old})
            final.append(r)
        # Re-admit explicit model links rejected by prior stage only where
        # source role, object and operation are independently verified.
        for o, w, res, sp, _prev in proposals:
            if o == "final" or str(sp) != str(c["span"]):
                continue
            if any(
                resource_same(res, r["resource"]) and operation_match(w["name"], r["work"]["name"])
                for r in final
                if unique_owner(chunks, r.get("quote")) is c
            ):
                continue
            hits = [
                f
                for f in frames
                if resource_same(res, f["resource"])
                and operation_match(w["name"], f["work"]["name"])
            ]
            if len(hits) == 1:
                f = hits[0]
                r = edge(
                    f["work"]["name"],
                    f["resource"]["name"],
                    f["resource"]["type"],
                    c["quote"],
                    grade=f["resource"].get("grade"),
                    count=f["resource"].get("count"),
                    cond=f.get("conditions"),
                    variant=f.get("variant_id"),
                )
                r["v1911_model_evidence"] = source_provenance(c, o, w, res)
                if not object_not_resource(r, c):
                    final.append(r)
                    audit.append(
                        {"span": c["span"], "kind": "recovered_explicit_link", "origin": o}
                    )
            elif (
                c.get("v199_source_layout")
                and verified_work(c)
                and source_support(w, "work", c)
                and source_support(res, res.get("type"), c)
            ):
                r = candidate_relation(w, res, c, o)
                table_fields(c, r)
                final.append(r)
                audit.append({"span": c["span"], "kind": "recovered_verified_cell", "origin": o})
    # Never discard a relation spanning multiple chunks solely for that reason.
    final.extend(
        r for r in out.get("relations", []) if unique_owner(chunks, r.get("quote")) is None
    )
    if not audit:
        return result
    unique: dict[str, Record] = {}
    for r in final:
        unique.setdefault(fingerprint(r), r)
    out["relations"] = list(unique.values())
    src = row.get("text_locator")
    if src:
        for rel in out["relations"]:
            if rel.get("evidence_locator"):
                continue
            locator_chunk = unique_owner(chunks, rel.get("quote"))
            if locator_chunk is None:
                continue
            offset = locator_chunk.get("start", 0) + locator_chunk["quote"].find(rel["quote"])
            if offset >= 0 and row["text"][offset : offset + len(rel["quote"])] == rel["quote"]:
                rel["evidence_locator"] = {
                    "doc_id": src["doc_id"],
                    "page": src["page"],
                    "start": src["start"] + offset,
                    "end": src["start"] + offset + len(rel["quote"]),
                    "offset_basis": src["offset_basis"],
                    "quote": rel["quote"],
                }
    out["v1911_recovery_audit"] = audit
    if out["relations"] and out.get("status") in ("empty", "failed", "invalid_response"):
        out["status"] = "partial"
        out["valid_empty"] = False
    validate(out["relations"], row["text"])
    return out


def install(v: RuntimeNamespace, p: RuntimeNamespace) -> None:
    old: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old(db, method, row, model, send)
        if method == "B3" or result is None:
            return result
        src = v.method_input(row)
        chunks = v.segments(src)
        if any(c.get("v195_norm") for c in chunks):
            return result
        attempts = [
            json.loads(a[0])
            for a in db.execute(
                "SELECT data FROM attempts WHERE method=? AND fid=? AND received=1 ORDER BY seq",
                (method, row["fragment_id"]),
            )
        ]
        return repair(src, chunks, result, attempts)

    p.run_one = run_one
