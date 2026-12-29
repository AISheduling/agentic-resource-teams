"""Export source-row/column proof for three technology charts without editing PDF."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from nir_project._engine.source_rows import source_pages, source_row
from nir_project.data_io import Record

DOCS = {"SRC.TK_INNER_380", "SRC.TTK_WALLS", "SRC.TK_OUTER_3"}


def export() -> Record:
    result: dict[str, list[Record]] = {d: [] for d in sorted(DOCS)}
    for ident, data in source_pages().items():
        doc, pg = ident.rsplit(":", 1)
        if doc not in result:
            continue
        page = int(pg)
        for raw in data["rows"]:
            a, b = raw["start"], raw["end"]
            row = {"text_locator": {"doc_id": doc, "page": page, "start": a, "end": b}}
            proof = source_row(row, {"start": 0, "end": b - a, "table_id": raw["table_id"]})
            if proof:
                result[doc].append(proof)
    return {
        "documents": result,
        "counts": {
            d: {
                "physical_rows": len(rows),
                "kinds": dict(Counter(r["kind"] for r in rows)),
                "ditto_chains": sum(bool(r.get("continuation")) for r in rows),
                "cross_page_headers": sum(
                    bool(r.get("header", {}).get("adjacent_page_proof")) for r in rows
                ),
            }
            for d, rows in result.items()
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output already exists; choose a different name")
    report = export()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
