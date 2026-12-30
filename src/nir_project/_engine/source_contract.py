"""Common conservative final stage. Existing model edges are not replaced."""

from __future__ import annotations

import copy
import re
from collections import Counter

from nir_project._engine.frame_contract import status_fix
from nir_project._engine.norm_details import split_work
from nir_project._engine.norm_geometry import finalise as base_finalise
from nir_project._engine.norm_geometry import norm_relation as base_relation
from nir_project._engine.norm_geometry import quality_scope, same_entity
from nir_project._engine.operation_frames import finalise as frame_finalise
from nir_project.core.normalization import name_form
from nir_project.core.schema import validate
from nir_project.data_io import Record, prediction_record


def norm_relation(chunk: Record) -> Record | None:
    r = base_relation(chunk)
    if r:
        d = chunk["v195_norm"]
        r["work"]["attributes"].update(d.get("work_attributes", {}))
        r["conditions"] = d.get("work_conditions")
    return r


def put_missing(d: Record, k: str, v: object) -> None:
    if d.get(k) is None and v is not None:
        d[k] = v


def omitted_specification(r: Record, d: Record) -> bool:
    """A model label lost a literal suffix in a single verified catalogue row."""
    res = r["resource"]
    if res["type"] != d["resource_type"] or not d.get("resource_code"):
        return False
    label = name_form(res["name"]).strip(" ,;")
    literal = name_form(d["resource_name"])
    if not literal.startswith(label) or len(label.split()) < 2:
        return False
    tail = literal[len(label) :].strip(" ,;")
    # Only explicit catalogue specifications, not a different object or a
    # fuzzy semantic match. Never equate two different stated grades.
    return bool(
        re.fullmatch(
            r"(?:марка\s+)?[мm]\s*\d+(?:[.,]\d+)?|(?:марка|класс|сорт|диаметр|длина|ширина|толщина|высота|размеры)\s+[^;]+|\d+(?:[,.]\d+)?(?:\s*[хx×]\s*\d+(?:[,.]\d+)?)+\s*(?:мм|см)",
            tail,
            re.I,
        )
    )


def norm_matches(r: Record, d: Record) -> bool:
    res = r["resource"]
    return res["type"] == d["resource_type"] and (
        omitted_specification(r, d)
        or any(
            same_entity(res["name"], s) for s in (d["resource_name"], d["literal_resource_name"])
        )
    )


def norm_finalize(row: Record, chunks: list[Record], result: Record, method: str) -> Record:
    if result is None:
        return None
    if method == "B3":
        return base_finalise(row, chunks, result, method)
    out = copy.deepcopy(result)
    kept = []
    audit = []
    matched = set()
    norms = [c for c in chunks if "v195_norm" in c]
    for r in out.get("relations", []):
        owners = [c for c in norms if r["quote"] in c["quote"] or c["quote"] in r["quote"]]
        if len(owners) != 1:
            kept.append(r)
            continue
        c = owners[0]
        d = c["v195_norm"]
        status = d["status"]
        if status == "blank_selected":
            audit.append({"reason": "selected_cell_blank", "relation": r})
            continue
        if status != "verified":
            audit.append({"reason": "unresolved_source_preserve_model", "status": status})
            kept.append(r)
            continue
        if not norm_matches(r, d):
            # A different model label can be a valid lexical paraphrase. Do not
            # delete it solely because a dictionary did not recognize it.
            audit.append({"reason": "unconfirmed_resource_label_preserve_model", "relation": r})
            kept.append(r)
            continue
        # Work name is not overwritten. Explicit code, unit and selected numeric
        # value are authoritative; keep old values in audit if disproved.
        previous = copy.deepcopy(r)
        w, res = r["work"], r["resource"]
        if w["attributes"].get("norm_code") not in (None, d["code"]):
            audit.append({"reason": "conflicting_norm_code", "relation": r})
            continue
        if omitted_specification(r, d) or (
            name_form(res["name"]) == name_form(d["literal_resource_name"])
            and name_form(res["name"]) != name_form(d["resource_name"])
        ):
            res["name"] = d["resource_name"]
            if "canonical_name" in res:
                res["canonical_name"] = res["name"]
        w["attributes"]["norm_code"] = d["code"]
        for k, v in d.get("work_attributes", {}).items():
            put_missing(w["attributes"], k, v)
        for k in ("quantity", "unit", "per_quantity", "per_unit"):
            if d.get(k) is not None:
                res[k] = d[k]
        if d["value"] in ("П", "п"):
            res["quantity"] = None
        put_missing(w, "quantity", d.get("per_quantity"))
        put_missing(w, "unit", d.get("per_unit"))
        put_missing(r, "conditions", d.get("work_conditions"))
        if "average_grade" in d:
            put_missing(res, "average_grade", d["average_grade"])
        r["norm_source"] = copy.deepcopy(d)
        if r != previous:
            audit.append({"reason": "verified_norm_fields", "before": previous})
        kept.append(r)
        matched.add(c["span"])
    out["relations"] = kept
    out["v198_norm_audit"] = audit
    out["v195_norm_statuses"] = dict(Counter(c["v195_norm"]["status"] for c in norms))
    if norms and (
        any(
            c["v195_norm"]["status"] not in {"verified", "blank_selected"}
            or c["v195_norm"]["status"] == "verified"
            and c["span"] not in matched
            for c in norms
        )
        or audit
        and not kept
    ):
        if out.get("status") not in {"invalid_response", "failed"}:
            out["status"] = "partial"
        out["valid_empty"] = False
    return out


def finalise(row: Record, chunks: list[Record], result: Record, method: str) -> Record:
    if result is None:
        return None
    out = copy.deepcopy(result)
    if method == "B3":
        out = frame_finalise(row, chunks, out, method)
        from nir_project._engine.resource_roles import norm_edges, occupational_edges, quality_edges

        for c in chunks:
            existing = [r for r in out["relations"] if r["quote"] in c["quote"]]
            candidates = norm_edges(c) + occupational_edges(row, c)
            if c["kind"] == "quality_control" and c["content"].get("header_evidence"):
                candidates += quality_edges(row, c)
                for r in existing:
                    if r.get("v195_quality_evidence") and r["work"]["name"].startswith(
                        "контроль качества"
                    ):
                        for x in candidates:
                            if x["resource"]["type"] == r["resource"]["type"] and same_entity(
                                x["resource"]["name"], r["resource"]["name"]
                            ):
                                r["work"]["name"] = x["work"]["name"]
                                break
            for candidate in candidates:
                if not any(
                    r["resource"]["type"] == candidate["resource"]["type"]
                    and (
                        candidate["resource"]["type"] == "norm"
                        or same_entity(r["resource"]["name"], candidate["resource"]["name"])
                    )
                    for r in existing
                ):
                    out["relations"].append(candidate)
                    existing.append(candidate)
        if out["relations"] and out.get("status") == "empty":
            out["status"] = "ok"
        # Newly added edges need reproducible evidence locators.
        for r in out["relations"]:
            if not r.get("evidence_locator"):
                prediction_record(row, [r])
    for r in out.get("relations", []):
        w = r["work"]
        old = w["name"]
        name, attrs, condition = split_work(old)
        # Existing labels are segmented only when components are literally
        # grounded in the local quote or selected declaration.
        d = r.get("norm_source", {})
        evidence = " ".join(
            [r["quote"], d.get("title", ""), d.get("variant_source", ""), row.get("context") or ""]
        )
        if (
            name != old
            and all(
                str(x).casefold() in evidence.casefold() or name_form(old) in name_form(evidence)
                for x in ([condition] if condition else [])
            )
            and (
                not attrs
                or name_form(old) in name_form(evidence)
                or all(w["attributes"].get(k) == v for k, v in attrs.items())
            )
            and all(w["attributes"].get(k) in (None, v) for k, v in attrs.items())
            and r.get("conditions") in (None, condition)
        ):
            w["name"] = name
            if "canonical_name" in w:
                w["canonical_name"] = name
            for k, v in attrs.items():
                put_missing(w["attributes"], k, v)
            put_missing(r, "conditions", condition)
            r["v198_original_work_name"] = old
        owners = [c for c in chunks if c["kind"] == "quality_control" and r["quote"] in c["quote"]]
        if len(owners) == 1:
            quality_scope(row, r, owners[0])
    validate(out.get("relations", []), row["text"])
    if "semantic_status" in out:
        out["semantic_status"] = out.get("status")
    if method != "B3":
        out = status_fix(out, chunks)
        if (
            not out.get("relations")
            and out.get("execution_status") == "completed"
            and out.get("status") == "empty"
        ):
            # Positive structural evidence is not a valid zero-relation response.
            positive = any(c.get("v195_norm", {}).get("status") == "verified" for c in chunks)
            if positive:
                out.update(status="partial", semantic_status="partial", valid_empty=False)
    if not out.get("relations") and out.get("execution_status") == "completed":
        from nir_project._engine.operation_frames import is_negative_only, is_reference_only

        proven = bool(chunks) and all(
            c["kind"] == "non_assertion"
            or c.get("v195_norm", {}).get("status") == "blank_selected"
            or c["kind"] == "prose"
            and (is_negative_only(c["quote"]) or is_reference_only(c["quote"]))
            for c in chunks
        )
        out["valid_empty"] = bool(proven and out.get("status") == "empty")
        out["v198_empty_evidence"] = "verified_nonassertion" if proven else "not_verified_empty"
    return out
