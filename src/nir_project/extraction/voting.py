"""Conservative whole-record voting; agreement is a draft, not ground truth."""

from collections import Counter
from typing import Any

from nir_project.baseline.gateway import MODELS
from nir_project.data_io import Record, prediction_record
from nir_project.evaluation.metrics import key
from nir_project.extraction.schema import validate


def signature(relations: list[Record]) -> frozenset[Any]:
    singles: Counter[Any] = Counter()
    groups: dict[str, Counter[Any]] = {}
    for rel in relations:
        item = key(rel, strict=True)
        label = rel.get("variant_id")
        if label is None:
            singles[("single", item)] += 1
        else:
            groups.setdefault(label, Counter())[item] += 1
    for members in groups.values():
        singles[("group", frozenset(members.items()))] += 1
    return frozenset(singles.items())


def vote(row: Record, answers: dict[str, Record]) -> Record:
    """Require 3 of 4 complete matching responses; never merge alternatives."""
    counts: Counter[Any] = Counter()
    groups: dict[Any, list[str]] = {}
    usable: dict[str, list[Record]] = {}
    failures: list[str] = []
    for model in MODELS:
        answer = answers.get(model)
        if answer is None or answer.get("error"):
            failures.append(model)
            continue
        try:
            rels = validate(answer["relations"], row["text"])
            # Repeated identical quotes have ambiguous char offsets.
            if any(row["text"].count(r["quote"]) != 1 for r in rels):
                raise ValueError("ambiguous quote")
            sig = signature(rels)
        except (ValueError, KeyError, TypeError):
            failures.append(model)
            continue
        counts[sig] += 1
        groups.setdefault(sig, []).append(model)
        usable[model] = rels
    base = {
        **row,
        "relations": None,
        "proposed_relations": None,
        "valid_models": list(usable),
        "failed_or_missing_models": failures,
        "review_status": "manual_review",
        "agreement": max(counts.values(), default=0),
    }
    if base["agreement"] < 3:
        return base
    winner = counts.most_common(1)[0][0]
    voters = groups[winner]
    candidate = prediction_record(row, usable[voters[0]])["relations"]
    return {
        **base,
        "proposed_relations": candidate,
        "agreeing_models": voters,
        "review_status": "consensus_draft" if candidate else "consensus_empty_needs_review",
    }
