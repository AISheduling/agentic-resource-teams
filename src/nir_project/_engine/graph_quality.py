"""Bounded source evidence hints and optional logical-alternative diagnostic."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.core.grounding import match_words
from nir_project.data_io import Record
from nir_project.evaluation.metrics import key

# Only explicit numbered prose references, never proximity or guessed ID.
NUMBERED = re.compile(r"^\s*(?:операци[яи]|работа)\s*(?:№\s*)?(\d+)\s*[:.\)–—-]", re.I)
REF = re.compile(
    r"\b(?:для|при выполнении|при проведении)\s+(?:операции|работы)\s*(?:№\s*)?(\d+)\b", re.I
)
BOUNDARY = re.compile(r"^\s*(?:\d+\.\d+\s+|раздел\s+\d+|итого\b|всего\b)", re.I)


def numbered_reference(work: Record, resource: Record, chunks: dict[int, Record]) -> bool:
    from nir_project._engine.context_graph import NEG, USE

    a, b = chunks.get(work["span"], {}), chunks.get(resource["span"], {})
    if (
        not a
        or not b
        or a.get("kind") != "prose"
        or b.get("kind") != "prose"
        or work["span"] >= resource["span"]
    ):
        return False
    q = a["quote"]
    t = b["quote"]
    n = NUMBERED.search(q)
    ref = REF.search(t)
    if not n or not ref or n[1] != ref[1] or not USE.search(t) or NEG.search(t):
        return False
    if not match_words(work["name"], q) or not match_words(resource["name"], t):
        return False
    # Number uniqueness and continuity are checked within the entire fragment.
    definitions = [
        c
        for c in chunks.values()
        if c.get("kind") == "prose" and (m := NUMBERED.search(c["quote"])) and m[1] == n[1]
    ]
    if len(definitions) != 1:
        return False
    return all(
        chunks.get(i, {}).get("kind") == "prose" and not BOUNDARY.search(chunks[i]["quote"])
        for i in range(work["span"] + 1, resource["span"] + 1)
    )


def attribute_hints(
    v: RuntimeNamespace,
    row: Record,
    group: list[str],
    local: Record,
    inventory: Record | None,
    chunks: dict[int, Record] | Record,
    phase: str,
) -> list[Record]:
    """Source-only proposals. No extra API call or replacement of accepted
    fields. Include only scoped evidence, and keep a hard independent cap."""
    import json

    from nir_project._engine.context_graph import scoped_chunk
    from nir_project._engine.strict_attributes import properties

    scope = {int(k): c for k, c in chunks.items()}
    inv = inventory or {}
    items = []
    if phase == "primary":
        for e in local.get("inventory", {}).get("links", []):
            w = next((x for x in local["inventory"]["works"] if x["id"] == e["work_id"]), None)
            r = next(
                (x for x in local["inventory"]["resources"] if x["id"] == e["resource_id"]), None
            )
            if w and r and w["span"] == r["span"]:
                items.append({"span": w["span"], "work_id": w["id"], "resource_id": r["id"]})
    elif phase == "review":
        items = local.get("draft", [])
    out: list[Record] = []
    fields = (
        "work_quantity",
        "work_unit",
        "quantity",
        "unit",
        "per_quantity",
        "per_unit",
        "grade",
        "count",
        "attributes",
    )
    for d in items:
        try:
            x = v.assign_ids(d, inv)
            if not all(x.get(k) for k in ("work", "name", "type")):
                continue
            chunk = scoped_chunk(row, x, scope[x["span"]], scope, inv)
            props = properties(x, chunk)
            hints = {
                k: props[k]
                for k in fields
                if k in props
                and props[k] not in (None, {})
                and (phase == "primary" or props[k] != x.get(k))
            }
            if not hints:
                continue
            record = {
                "span": x["span"],
                "work_id": x.get("work_id"),
                "resource_id": x.get("resource_id"),
                "values": hints,
                "source_span": x["span"],
            }
            if phase == "review":
                record["id"] = d.get("id")
            if chunk.get("table_header_context") and "work_unit" in hints:
                record["header_evidence"] = chunk["table_header_context"][-1][:180]
            if chunk.get("work_context") and ("attributes" in hints or "per_quantity" in hints):
                record["heading_evidence"] = chunk["work_context"][:220]
            if (
                len(json.dumps(out + [record], ensure_ascii=False, separators=(",", ":")).encode())
                <= 1100
            ):
                out.append(record)
        except (ValueError, TypeError, KeyError):
            continue
    return out


def logical_key(
    tree: Record, relations: list[Record], strict: bool = False, depth: int = 0
) -> tuple[Any, tuple[Any, ...]] | tuple[str, tuple[Any, ...]]:
    """Canonical associative/commutative AND/OR tree. Do not distribute or
    minimize expressions; preserve multiplicity and reject malformed leaves."""
    if depth > 20 or not isinstance(tree, dict):
        raise ValueError("invalid logical tree")
    if "relation_index" in tree:
        i = tree["relation_index"]
        if type(i) is not int or not 0 <= i < len(relations) or set(tree) != {"relation_index"}:
            raise ValueError("invalid relation index")
        return ("LEAF", key(relations[i], strict))
    op = tree.get("op")
    children = tree.get("children")
    if op not in ("OR", "AND") or not isinstance(children, list) or len(children) < 2:
        raise ValueError("invalid operator")
    parts: list[tuple[object, ...]] = []
    for x in children:
        k = logical_key(x, relations, strict, depth + 1)
        if k[0] == op:
            parts.extend(k[1])
        else:
            parts.append(k)
    return (op, tuple(sorted(parts, key=repr)))


def record_trees(row: Record, strict: bool = False, include_flat: bool = False) -> Counter[Any]:
    relations = row.get("relations", [])
    out = []
    used = set()
    for expression in row.get("alternative_expressions", []):
        tree = expression.get("tree")
        if tree is None and expression.get("branches"):
            tree = {
                "op": "OR",
                "children": [
                    {
                        "op": "AND",
                        "children": [{"relation_index": i} for i in b["relation_indices"]],
                    }
                    if len(b["relation_indices"]) > 1
                    else {"relation_index": b["relation_indices"][0]}
                    for b in expression["branches"]
                    if b["relation_indices"]
                ],
            }
        out.append(logical_key(tree, relations, strict))

        def indices(t: Record) -> list[int]:
            if "relation_index" in t:
                return [t["relation_index"]]
            return [i for c in t["children"] for i in indices(c)]

        used.update(indices(tree))
    if include_flat:
        groups: dict[str, list[int]] = {}
        for i, r in enumerate(relations):
            if i not in used and r.get("variant_id") is not None:
                groups.setdefault(r["variant_id"], []).append(i)
        for ids in groups.values():
            if len(ids) > 1:
                out.append(
                    logical_key(
                        {"op": "OR", "children": [{"relation_index": i} for i in ids]},
                        relations,
                        strict,
                    )
                )
    return Counter(out)


def alternative_diagnostics(gold: Record, pred: Record) -> Record:
    """Score ONLY fragments explicitly annotated with logical expressions.
    An absent annotation is not a negative example. No gold inference."""
    annotated = [
        fid for fid, r in gold.items() if isinstance(r.get("alternative_expressions"), list)
    ]
    result: Record = {
        "annotated_fragments": len(annotated),
        "total_fragments": len(gold),
        "predicted_complex_expressions": sum(
            len(r.get("alternative_expressions", [])) for r in pred.values()
        ),
    }
    for strict in (False, True):
        tp = fp = fn = invalid = 0
        for fid in annotated:
            g = record_trees(gold[fid], strict)
            try:
                candidate = pred.get(fid, {})
                p = (
                    Counter()
                    if candidate.get("status") == "invalid_response"
                    else record_trees(candidate, strict, include_flat=True)
                )
            except (ValueError, TypeError, KeyError, IndexError):
                p = Counter()
                invalid += 1
            tp += sum((g & p).values())
            fp += sum((p - g).values())
            fn += sum((g - p).values())
        result["strict" if strict else "basic"] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if annotated and 2 * tp + fp + fn else None,
            "invalid_predictions": invalid,
        }
    return result
