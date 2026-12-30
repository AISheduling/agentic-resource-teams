"""Conservative source-only binary-choice validation, preserving Boolean graphs."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.data_io import Record

CHOICE = re.compile(r"\b(?:или|либо)\b", re.I)


def check_choices(row: Record, result: Record) -> None:
    relations = result.get("relations", [])
    audit: list[Record] = []
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in relations:
        if r.get("variant_id"):
            groups[r["variant_id"]].append(r)
    for group, members in groups.items():
        evidence = " ".join(dict.fromkeys(r["quote"] for r in members))
        # Explicit variant columns and norm codes need not contain the word
        # 'или'. Flag ambiguous provenance, never flatten or drop a group.
        if len(members) < 2:
            audit.append({"group": group, "decision": "single_member_requires_review"})
        elif not CHOICE.search(evidence):
            audit.append({"group": group, "decision": "verify_variant_column_or_norm"})
    if not result.get("alternative_expressions"):
        # Infer only a same-clause pair: two distinct resources, same work,
        # type and conditions. Reject compound choices, table norms and
        # existing group memberships; those require the Boolean parser.
        by_clause: dict[tuple[str, str, str, str], list[Record]] = defaultdict(list)
        for r in relations:
            q = r["quote"]
            if (
                r.get("variant_id")
                or r.get("alternative_logic")
                or r.get("norm_source")
                or r["resource"]["type"] not in {"equipment", "material"}
                or q not in row["text"]
                or len(CHOICE.findall(q)) != 1
                or re.search(r"[;\n]|\bи\b", q, re.I)
            ):
                continue
            by_clause[
                (q, name_form(r["work"]["name"]), r["resource"]["type"], str(r.get("conditions")))
            ].append(r)
        for (q, work, _, _), edges in by_clause.items():
            if len(edges) != 2:
                continue
            left, right = CHOICE.split(q)
            a, b = edges
            hits = [
                [match_words(e["resource"]["name"], part) for part in (left, right)] for e in edges
            ]
            if hits not in ([[True, False], [False, True]], [[False, True], [True, False]]):
                continue
            if name_form(a["resource"]["name"]) == name_form(b["resource"]["name"]):
                continue
            group = (
                "source-choice:"
                + hashlib.sha256((str(row.get("fragment_id", "")) + q + work).encode()).hexdigest()[
                    :16
                ]
            )
            for e in edges:
                e["variant_id"] = group
                e["source_alternative_evidence"] = q
            audit.append({"group": group, "decision": "verified_binary_choice", "quote": q})
    result["source_alternative_audit"] = audit
