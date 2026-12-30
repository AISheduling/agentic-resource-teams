"""Lossless response-shape repair at the batch boundary; no hidden gold."""

from __future__ import annotations

import copy
import json
import re

from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.norm_geometry import norm_supported
from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.data_io import Record

KINDS = {"labor", "equipment", "material", "norm"}


def frame_support(element: Record, kind: str, candidates: list[Record], chunk: Record) -> bool:
    from nir_project._engine.operation_frames import family, resource_match

    name = element.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    from nir_project.core.grounding import nums

    if not set(nums(name)).issubset(nums(chunk["quote"])):
        return False
    mention = element.get("mention")
    local = [c for c in candidates if chunk["quote"] in c["quote"] or c["quote"] in chunk["quote"]]
    if mention is not None and (
        not isinstance(mention, str)
        or not mention.strip()
        or name_form(mention) not in name_form(chunk["quote"])
    ):
        return False
    if kind == "work":
        return any(
            family(name) == family(c["work"]["name"])
            and (
                match_words(name, c["work"]["name"])
                or name_form(name) == name_form(c["work"]["name"])
            )
            for c in local
        )
    return any(resource_match({"type": kind, "name": name}, c["resource"]) for c in local)


def normalize_item(item: object, local: Record) -> object:
    if not isinstance(item, dict):
        return item
    x = copy.deepcopy(item)
    # Flatten the model's occasionally nested entity representation; reject
    # conflicting duplicate fields instead of choosing one.
    w = x.get("work")
    r = x.get("resource")
    if isinstance(w, dict):
        if not isinstance(w.get("name"), str):
            return item
        x["work"] = w["name"]
        if w.get("mention"):
            x.setdefault("work_mention", w["mention"])
    if isinstance(r, dict):
        for target, source in (("name", "name"), ("type", "type"), ("mention", "mention")):
            if source not in r:
                continue
            if target in x and x[target] != r[source]:
                return item
            x[target] = r[source]
        x.pop("resource", None)
    if isinstance(x.get("span"), str) and x["span"].isdigit():
        x["span"] = int(x["span"])
    span = x.get("span")
    if type(span) is not int or str(span) not in local.get("spans", {}):
        return x
    for field, family, label in (
        ("work_id", "works", "work"),
        ("resource_id", "resources", "name"),
    ):
        if not x.get(field):
            continue
        ents = [e for e in local.get("inventory", {}).get(family, []) if e.get("span") == span]
        explicit = x.get(label)

        def agrees(e: Record, explicit: object = explicit, family: str = family) -> bool:
            return (
                not isinstance(explicit, str) or name_form(explicit) == name_form(e["name"])
            ) and (family == "works" or x.get("type", e.get("type")) == e.get("type"))

        exact = [e for e in ents if x[field] == e["id"] and agrees(e)]
        aliases = [e for e in ents if str(x[field]) in e.get("source_ids", []) and agrees(e)]
        if len(exact) == 1:
            x[field] = exact[0]["id"]
        elif len(aliases) == 1:
            x[field] = aliases[0]["id"]
        elif (
            not exact
            and not aliases
            and isinstance(explicit, str)
            and explicit.strip()
            and (family == "works" or x.get("type") in KINDS)
        ):
            # A dropped ID does not license a relation. The existing parser
            # must independently validate the explicit name/mention and type.
            x.pop(field)
    return x


def adapt(v: RuntimeNamespace, row: Record, phase: str, local: Record, reply: Record) -> Record:
    """Repair representation before old strict scope filters; do not
    repair numbers or select a missing span with multiple candidates."""
    try:
        obj = v.json_answer(reply)
    except (ValueError, TypeError, KeyError, RecursionError):
        return reply
    if not isinstance(obj, dict):
        return reply
    out = copy.deepcopy(obj)
    if phase.startswith("inventory_rows_"):
        for family in ("works", "resources"):
            if not isinstance(out.get(family), list):
                continue
            for x in out[family]:
                if not isinstance(x, dict):
                    continue
                if isinstance(x.get("span"), str) and x["span"].isdigit():
                    x["span"] = int(x["span"])
                # A context-only work may bind to exactly one verified
                # selected norm row, never to an arbitrary prose span.
                if family == "works" and x.get("span") is None:
                    matches = [
                        c
                        for c in v.segments(row)
                        if str(c["span"]) in local.get("spans", {})
                        and c.get("v195_norm", {}).get("status") == "verified"
                        and norm_supported(x, "work", c)
                    ]
                    if len(matches) == 1:
                        x["span"] = matches[0]["span"]
    if phase.startswith("primary_rows_") and isinstance(out.get("items"), list):
        out["items"] = [normalize_item(x, local) for x in out["items"]]
    if phase.startswith("review_rows_"):
        if isinstance(out.get("add"), list):
            out["add"] = [normalize_item(x, local) for x in out["add"]]
        for field in ("update", "drop", "flag"):
            if isinstance(out.get(field), list):
                for x in out[field]:
                    if (
                        isinstance(x, dict)
                        and isinstance(x.get("id"), str)
                        and re.fullmatch(r"[1-9]\d*", x["id"])
                    ):
                        x["id"] = int(x["id"])
    if out == obj:
        return reply
    return dict(
        reply,
        raw=json.dumps(out, ensure_ascii=False, separators=(",", ":")),
        v197_raw_before_shape_repair=reply.get("raw"),
    )


def status_fix(result: Record, chunks: list[Record]) -> Record:
    """Do not convert failed model output or known positive source row to empty."""
    if not result or result.get("relations") or result.get("execution_status") != "completed":
        return result
    if result.get("status") not in {"invalid_response", "empty"}:
        return result
    if any(c.get("v195_norm", {}).get("status") == "verified" for c in chunks):
        return result
    inv = result.get("inventory") or {}
    batches = result.get("stage_batches") or {}
    if not {"inventory", "primary", "review"}.issubset(batches) or not all(
        a.get("quality_ok") and a.get("complete") for a in batches.values()
    ):
        return result
    if (
        inv.get("resources")
        or inv.get("links")
        or inv.get("rejected")
        or result.get("inventory_error")
        or result.get("primary_rejected_relations")
        or result.get("rejected_relations")
        or result.get("review_error")
    ):
        return result
    if result.get("primary_status") != "empty":
        return result
    # Only the independently recognized nonassertion can clear this
    # bookkeeping failure; empty positive prose remains a model miss.
    from nir_project._engine.operation_frames import is_negative_only, is_reference_only

    if not chunks or not all(
        c["kind"] == "non_assertion"
        or is_negative_only(c["quote"])
        or is_reference_only(c["quote"])
        for c in chunks
    ):
        return result
    out = copy.deepcopy(result)
    out.update(
        status="empty",
        semantic_status="empty",
        valid_empty=True,
        v197_status_reason="completed_valid_nonassertion_only_orphan_work",
    )
    return out
