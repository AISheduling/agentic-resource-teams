"""Verify every DEV locator against the corpus; apply explicit evidence-based corrections."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from nir_project.data_io import Record, prediction_record, read_jsonl, write_jsonl
from nir_project.extraction.schema import validate_fragment
from nir_project.retrieval.corpus import load_pages

CORRECTIONS = {
    "DEV-AUTO-SRC.TTK_WALLS:p6:859-912": "anaphora_crane",
    "DEV-AUTO-SRC.TTK_WALLS:p8:625-678": "anaphora_crane",
    # Resolve the full identifier by the exact source quotation below.
}
QUALIFICATION = "Рабочие, принимающие груз на рабочих местах каменщиков, должны быть обучены"


def audit(rows: list[Record], pages: dict[tuple[str, int], str]) -> tuple[list[Record], Record]:
    revised = copy.deepcopy(rows)
    checked = 0
    changes = []
    for row in revised:
        validate_fragment(row)
        fid = row["fragment_id"]
        locations = [
            row["text_locator"],
            *row.get("context_locators", []),
            *(rel["evidence_locator"] for rel in row["relations"]),
        ]
        for loc in locations:
            source = pages[loc["doc_id"], loc["page"]]
            start, end = loc["start"], loc["end"]
            if not (0 <= start < end <= len(source)) or source[start:end] != loc["quote"]:
                raise ValueError(f"{fid}: invalid source locator")
            checked += 1
        if row["text_locator"]["quote"] != row["text"]:
            raise ValueError(f"{fid}: source fragment differs")
        for rel in row["relations"]:
            loc = rel["evidence_locator"]
            base = row["text_locator"]
            if (
                loc["doc_id"] != base["doc_id"]
                or loc["page"] != base["page"]
                or not base["start"] <= loc["start"] < loc["end"] <= base["end"]
                or loc["quote"] != rel["quote"]
            ):
                raise ValueError(f"{fid}: evidence does not belong to fragment")
        if fid in CORRECTIONS:
            if "То же лицевого кирпича" not in row["text"] or "башенным краном" not in (
                row.get("context") or ""
            ):
                raise ValueError(f"{fid}: anaphora precondition failed")
            rel = copy.deepcopy(row["relations"][0])
            assert rel["resource"]["name"] == "поддон"
            rel["resource"]["name"] = "башенный кран"
            row["relations"].append(rel)
            changes.append({"fragment_id": fid, "reason": "То же: кран указан в предыдущей строке"})
        if row["text"].startswith(QUALIFICATION):
            for rel in row["relations"]:
                if rel["resource"]["name"] == "стропальщик":
                    # Certificate requirement does not assert a separately employed slinger.
                    rel["resource"]["name"] = "рабочий"
                    changes.append(
                        {
                            "fragment_id": fid,
                            "reason": (
                                "Удостоверение стропальщика — квалификация рабочего, "
                                "а не отдельная профессия"
                            ),
                        }
                    )
        prediction_record(row, row["relations"])
        validate_fragment(row)
        row["original_review_status"] = row.get("review_status")
        row["review_status"] = "source_span_verified_semantic_review_pending"
        row["source_verification"] = "exact_fragment_context_and_relation_locators"
    return revised, {
        "fragments": len(revised),
        "relations_before": sum(len(r["relations"]) for r in rows),
        "relations_after": sum(len(r["relations"]) for r in revised),
        "original_locators_verified": checked,
        "semantic_corrections": changes,
        "semantic_review": "targeted corrections only; not independent exhaustive gold annotation",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    if a.input.resolve() == a.output.resolve():
        p.error("preserve the original annotation file")
    rows = read_jsonl(a.input)
    if len(rows) != 120 or len({r["fragment_id"] for r in rows}) != 120:
        p.error("expected 120 unique DEV fragments")
    mapping = Path("configs/corpus_map.json")
    snapshot = json.loads(Path("configs/source_snapshot.json").read_text(encoding="utf-8"))
    for filename in json.loads(mapping.read_text(encoding="utf-8")).values():
        path = Path("data/corpus") / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["files"][path.as_posix()]:
            raise ValueError(f"source mismatch: {path}")
    pages = {(p.doc_id, p.number): p.text for p in load_pages(Path("data/corpus"), mapping)}
    reviewed, report = audit(rows, pages)
    write_jsonl(a.output, reviewed)
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
