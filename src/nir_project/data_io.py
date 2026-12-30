"""JSONL exchange, separating inputs from annotations."""

import json
from pathlib import Path
from typing import Any

Record = dict[str, Any]

INPUT_KEYS = (
    "fragment_id",
    "doc_id",
    "page",
    "text",
    "context",
    "context_locators",
    "text_locator",
    "target_norm_code",
)


def read_jsonl(path: Path) -> list[Record]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def method_input(row: Record) -> Record:
    if row.get("context") and not row.get("context_locators"):
        raise ValueError(f"{row['fragment_id']}: unlocated context; run prepare_dataset first")
    return {key: row[key] for key in INPUT_KEYS if key in row}


def prediction_record(row: Record, relations: list[Record]) -> Record:
    """Carry the exact source span, in addition to the relation's own quotation."""
    source = row.get("text_locator")
    for rel in relations:
        if source:
            pos = row["text"].find(rel["quote"])
            if pos < 0:
                raise ValueError("quote absent from source fragment")
            rel["evidence_locator"] = dict(
                doc_id=source["doc_id"],
                page=source["page"],
                start=source["start"] + pos,
                end=source["start"] + pos + len(rel["quote"]),
                offset_basis=source["offset_basis"],
                quote=rel["quote"],
            )
    return dict(
        fragment_id=row["fragment_id"],
        doc_id=row.get("doc_id"),
        page=row.get("page"),
        text_locator=source,
        context_locators=row.get("context_locators", []),
        relations=relations,
    )
