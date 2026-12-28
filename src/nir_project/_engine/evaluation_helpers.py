"""Source validation and per-document reporting."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.core import pdf_layout as layout
from nir_project.data_io import Record, method_input

DEV = Path("data/prepared/dev120.jsonl")
OLD = Path("data/prepared/test40.jsonl")
METHODS = ("B3", "B0", "B1", "B2")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate_source(row: Record) -> Record:
    """Check all declared spans and context, with no reference data in input."""
    src = method_input(row)
    for loc, quote in [(src["text_locator"], src["text"])] + [
        (loc, loc["quote"]) for loc in src.get("context_locators", [])
    ]:
        page = layout.pages()[loc["doc_id"], loc["page"]]
        if page[loc["start"] : loc["end"]] != quote:
            raise ValueError(f"{row['fragment_id']}: locator differs from corpus")
    ctx = " ".join((src.get("context") or "").split())
    if ctx != " ".join(" ".join(c["quote"] for c in src.get("context_locators", [])).split()):
        raise ValueError(f"{row['fragment_id']}: context differs from verified quotes")
    return src


def forbidden(*args: object, **kwargs: object) -> None:
    raise AssertionError("Network dispatch forbidden during offline audit")


def metrics(
    v: RuntimeNamespace, rows: list[Record], predictions: dict[str, Record]
) -> dict[Any, Record]:
    gold = {r["fragment_id"]: r for r in rows}
    result = {}
    for doc in ["ALL"] + sorted({r["doc_id"] for r in rows}):
        g = {fid: r for fid, r in gold.items() if doc == "ALL" or r["doc_id"] == doc}
        p = {fid: predictions[fid] for fid in g}
        scores, errors = v.evaluate(g, p)
        result[doc] = {
            **{k: scores[k] for k in ("basic", "strict", "normalized_basic", "normalized_strict")},
            "relations": sum(len(r["relations"]) for r in p.values()),
            "statuses": dict(Counter(r.get("status", "unknown") for r in p.values())),
            "invalid_or_failed": len(errors),
        }
    return result
