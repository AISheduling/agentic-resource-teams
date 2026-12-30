"""Recover model-proposed norm relations using verified source row/column evidence.

No reference labels, evaluation code, baseline predictions or fragment IDs.
An unlinked source row is not a prediction.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence

from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.model_repair import norm_label, norm_scope
from nir_project._engine.norm_geometry import match_words, norm_relation, nums, same_entity
from nir_project._engine.source_contract import norm_matches
from nir_project.baseline.gateway import Sender
from nir_project.core.normalization import name_form
from nir_project.core.response_json import decode_response
from nir_project.core.schema import validate
from nir_project.data_io import Record


def unique_owner(chunks: list[Record], quote: object) -> Record | None:
    if not isinstance(quote, str) or not quote.strip():
        return None
    owners = [c for c in chunks if quote in c["quote"] or c["quote"] in quote]
    return owners[0] if len(owners) == 1 else None


def scope_condition(relation: Record, c: Record) -> Record:
    """The declaration qualifies the selected norm, not each resource row."""
    d = c["v195_norm"]
    condition = relation.get("conditions")
    qualifier = d.get("work_conditions")
    if (
        isinstance(condition, str)
        and qualifier
        and name_form(condition) == name_form(qualifier)
        and name_form(condition) not in name_form(c["quote"])
        and name_form(condition) in name_form(d.get("variant_source") or d.get("title") or "")
    ):
        relation["conditions"] = None
    return relation


def work_matches(w: Record, d: Record) -> bool:
    name = w.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    labels = [
        d.get(k) for k in ("work_name", "title", "group_heading", "variant_source", "variant")
    ]
    if any(same_entity(name, s) for s in labels if s and not s.startswith("при ")):
        return True
    # A model may name a nominal table heading as an operation.
    action = re.match(r"^(?:устройство|возведение|выполнение)\s+(.+)$", name_form(name))
    if action and any(same_entity(action[1], s) for s in labels[:2] if s):
        return True
    # Ellipsis across a table title and selected variant. Require the operation
    # identity, and all lexical/numeric qualifiers to be supported jointly.
    scope = " ".join(s for s in labels if s)
    title = name_form(d.get("title") or "")
    first = name_form(name).split()[0]
    if first != title.split(" ")[0] or len(name_form(name).split()) < 3:
        return False
    return bool(match_words(name, scope) and set(nums(name)) <= set(nums(scope)))


def resource_matches(r: Record, c: Record) -> bool:
    d = c["v195_norm"]
    name = r.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    if r.get("type") == d["resource_type"] and (
        norm_label(name, d["resource_name"]) or norm_matches({"resource": r}, d)
    ):
        return True
    # Only an explicitly human-hour consumption row may repair a labor/unit
    # label into a norm. Never applies to a crew or a machine consumption row.
    if d["resource_type"] != "norm" or d.get("unit") != "чел.-ч":
        return False
    n = name_form(name)
    quote = name_form(c["quote"])
    if d["resource_name"] == "затраты труда" and "средний разряд" in quote:
        return bool(
            re.fullmatch(r"средний разряд(?: работы)?|(?:\d+[,.]?\d*\s+)?чел\.?-ч\.?", n)
            and (not nums(n) or set(nums(n)) <= set(nums(quote)))
        )
    if d["resource_name"] == "затраты труда машинистов" and "машинист" in quote:
        return bool(
            re.fullmatch(r"машинист\w*|(?:\d+[,.]?\d*\s+)?чел\.?-ч\.?", n)
            and (not nums(n) or set(nums(n)) <= set(nums(quote)))
        )
    return False


def inventory_pairs(snapshot: Record) -> Iterator[tuple[Record, Record, int | None]]:
    """Use only model-declared links; resolve originally quarantined IDs too."""
    if not isinstance(snapshot, dict):
        return
    entities: dict[str, defaultdict[str, list[Record]]] = {
        "works": defaultdict(list),
        "resources": defaultdict(list),
    }
    links = list(snapshot.get("links", []))
    all_entities = [(kind, e) for kind in entities for e in snapshot.get(kind, [])]
    for q in snapshot.get("quarantined_candidates", []):
        kind, e = q.get("family"), q.get("candidate")
        if not isinstance(e, dict):
            continue
        if kind in entities:
            all_entities.append((kind, e))
        elif kind == "link":
            links.append(e)
    for kind, e in all_entities:
        if not isinstance(e, dict):
            continue
        for ident in set([e.get("id"), *e.get("source_ids", [])]):
            if ident and e not in entities[kind][ident]:
                entities[kind][ident].append(e)
    for link in links:
        ws, rs = (
            entities["works"][link.get("work_id")],
            entities["resources"][link.get("resource_id")],
        )
        if (
            len(ws) == len(rs) == 1
            and rs[0].get("span") is not None
            and ws[0].get("span") in (None, rs[0].get("span"))
        ):
            yield ws[0], rs[0], rs[0].get("span")


def raw_inventory_pairs(attempts: Sequence[Record]) -> Iterator[tuple[Record, Record, int | None]]:
    # IDs are local to one response, including retries. Never join batches.
    for attempt in attempts:
        if not str(attempt.get("phase", "")).startswith("inventory"):
            continue
        try:
            snapshot, _ = decode_response(attempt)
            if not all(isinstance(snapshot.get(k), list) for k in ("works", "resources", "links")):
                continue
            yield from inventory_pairs(snapshot)
        except (ValueError, TypeError, KeyError, AttributeError):
            continue


def repair(
    row: Record, chunks: list[Record], result: Record, attempts: Sequence[Record] = ()
) -> Record:
    if result is None:
        return None
    norms = [c for c in chunks if c.get("v195_norm", {}).get("status") == "verified"]
    if not norms:
        return result
    out = copy.deepcopy(result)
    audit = []
    final = out.get("relations", [])
    stages = out.get("stage_predictions") or {}
    raw_pairs = list(raw_inventory_pairs(attempts))
    for c in norms:
        d = c["v195_norm"]
        owned = [r for r in final if unique_owner(chunks, r.get("quote")) is c]
        for r in owned:
            old = r.get("conditions")
            scope_condition(r, c)
            if old != r.get("conditions"):
                audit.append({"span": c["span"], "reason": "declaration_condition", "value": old})
        candidates = []
        for origin, relations in [
            ("final", owned),
            *[(k, stages.get(k, [])) for k in ("review", "primary", "recovery")],
        ]:
            if not isinstance(relations, list):
                continue
            for r in relations:
                if unique_owner(chunks, r.get("quote")) is c:
                    candidates.append((origin, r["work"], r["resource"], r))
        for w, res, span in inventory_pairs(stages.get("inventory", {})):
            if str(span) == str(c["span"]):
                candidates.append(("linked_inventory", w, res, None))
        for w, res, span in raw_pairs:
            if str(span) == str(c["span"]):
                candidates.append(("raw_inventory_link", w, res, None))
        selected = next(
            (
                (origin, w, res, r)
                for origin, w, res, r in candidates
                if (w.get("attributes") or {}).get("norm_code") in (None, d["code"])
                and work_matches(w, d)
                and resource_matches(res, c)
            ),
            None,
        )
        if selected is None:
            continue
        origin, w, res, old = selected
        resolved = norm_relation(c)
        assert resolved is not None, "Verified norm row must yield a relation"
        # Keep the existing agreement on work identity when it is already a
        # complete selected scope; otherwise resolve an ellipsis using header.
        # Canonical identity is the selected declaration, not a model's
        # paraphrase of a nominal heading. Retain the original in evidence.
        scope = dict(d)
        variant = name_form(d.get("variant_source") or "")
        if re.match(r"(?:неармированных|армированных)\b", variant):
            scope["group_heading"] = d["work_name"] + " " + variant
        label = norm_scope(d["work_name"], scope)
        if old is not None:
            prior = norm_scope(w["name"], scope)
            if same_entity(prior, label):
                label = prior
        resolved["work"]["name"] = label
        resolved["work"]["attributes"].update(d.get("work_attributes", {}))
        # Code and source declaration already identify the design variant.
        # Do not duplicate its qualifiers into unrelated relation attributes.
        if old:
            resolved["conditions"] = old.get("conditions")
            scope_condition(resolved, c)
        resolved["v1910_verified_model_link"] = {
            "stage": origin,
            "work": w["name"],
            "resource": res["name"],
        }
        # Keep non-row predictions intact, but a verified selected consumption
        # row represents one resource. Competing aliases are not separate edges.
        final = [r for r in final if not any(r is x for x in owned)] + [resolved]
        audit.append(
            {
                "span": c["span"],
                "reason": "verified_model_link",
                "origin": origin,
                "prior_edges": len(owned),
                "work": w["name"],
                "resource": res["name"],
            }
        )
    out["relations"] = final
    out["v1910_norm_recovery"] = audit
    if final and out.get("status") in {"empty", "invalid_response", "failed"}:
        out["status"] = "partial"
        out["valid_empty"] = False
    validate(final, row["text"])
    return out


def install(v: RuntimeNamespace, p: RuntimeNamespace) -> None:
    old_run: Callable[..., Record | None] = p.run_one

    def run_one(
        db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
    ) -> Record | None:
        result = old_run(db, method, row, model, send)
        if method == "B3" or result is None:
            return result
        src = v.method_input(row)
        chunks = v.segments(src)
        if not any(c.get("v195_norm", {}).get("status") == "verified" for c in chunks):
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
