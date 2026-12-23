"""Generate private review queues, grounded synthetic DEV queries and partial qrels."""

import argparse
from pathlib import Path

from nir_project.data_io import Record, read_jsonl, write_jsonl
from nir_project.extraction.prepare_dataset import prepare_row
from nir_project.extraction.schema import validate
from nir_project.retrieval.corpus import Page, load_pages
from nir_project.retrieval.passages import split_page

TEMPLATES = (
    "{work}: {resource}",
    "Какие ресурсы предусмотрены для работы {work}? Интересует {resource}.",
    "Нормативные сведения по работе {work}, ресурс {resource}",
    "Найти в технологической документации {resource} для работы {work}",
    "Работы: {work}. Какие характеристики ресурса {resource} указаны?",
    "Где в источниках описаны {work} и {resource}?",
    "Строительные работы {work} — сведения о ресурсе {resource}",
    "Нужен фрагмент документа: {work}; {resource}",
)


def variants(row: Record, page: Page) -> list[Record]:
    """Synthetic query wording, not invented source text or new labeled relations."""
    if not row["relations"]:
        return []
    work = row["relations"][0]["work"]["name"]
    attrs = row["relations"][0]["work"]["attributes"]
    if attrs.get("thickness_mm"):
        work += f" толщиной {attrs['thickness_mm']} мм"
    resources = ", ".join(sorted({rel["resource"]["name"] for rel in row["relations"]}))
    source = row["text_locator"]
    # Candidate labels: only spans intersecting the annotated local evidence;
    # all are partial and must be reviewed before a final benchmark.
    relevant = sorted(
        {
            f.id
            for f in split_page(page)
            if any(
                rel["quote"] in f.text and f.start < source["end"] and f.end > source["start"]
                for rel in row["relations"]
            )
        }
    )
    return [
        dict(
            query_id=f"{row['fragment_id']}-Q{i:02}",
            query=template.format(work=work, resource=resources),
            relevant=relevant,
            judgment="partial",
            review_status="draft",
            parent_id=row["fragment_id"],
            generation="template_from_dev_annotation",
            source_locator=source,
        )
        for i, template in enumerate(TEMPLATES, 1)
    ]


def validate_additions(rows: list[Record], by_page: dict[tuple[str, int], Page]) -> None:
    for row in rows:
        page = by_page[row["doc_id"], row["page"]]
        locator = row["text_locator"]
        if page.locator(locator["start"], locator["end"]) != locator:
            raise ValueError(f"source mismatch: {row['fragment_id']}")
        if row["text"] != locator["quote"] or row["relations"] is not None:
            raise ValueError("unapproved additions must have relations=null")
        for context in row["context_locators"]:
            source = by_page[context["doc_id"], context["page"]]
            if source.locator(context["start"], context["end"]) != context:
                raise ValueError("context mismatch")
        if row.get("proposed_relations") is not None:
            validate(row["proposed_relations"], row["text"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    parser.add_argument(
        "--test-additions", type=Path, default=Path("data/review/test_additions.jsonl")
    )
    args = parser.parse_args()
    pages = load_pages(Path("data/corpus"), Path("configs/corpus_map.json"))
    by_page = {(p.doc_id, p.number): p for p in pages}
    dev, test = [
        [prepare_row(r, pages) for r in read_jsonl(Path(f"data/annotations/{split}.jsonl"))]
        for split in ("dev", "test")
    ]
    if {r["doc_id"] for r in dev} & {r["doc_id"] for r in test}:
        raise ValueError("DEV/TEST documents overlap")
    for split, rows in (("dev", dev), ("test", test)):
        write_jsonl(args.out / f"{split}.jsonl", rows)
    queries = [q for row in dev for q in variants(row, by_page[row["doc_id"], row["page"]])]
    write_jsonl(args.out / "retrieval/dev_synthetic_candidates.jsonl", queries)
    # One variant per evidence parent for a small diagnostic; no pseudo-replication.
    diagnostic = [q for q in queries if q["query_id"].endswith("Q01") and q["relevant"]]
    write_jsonl(args.out / "retrieval/dev.jsonl", diagnostic)
    queue = [{**r, "review_status": "legacy_draft_needs_verification"} for r in test]
    if args.test_additions.exists():
        additions = read_jsonl(args.test_additions)
        validate_additions(additions, by_page)
        if any(r["doc_id"] not in {x["doc_id"] for x in test} for r in additions):
            raise ValueError("new TEST candidates must belong to held-out documents")
        queue.extend(additions)
    if len({r["fragment_id"] for r in queue}) != len(queue):
        raise ValueError("duplicate TEST candidate IDs")
    write_jsonl(args.out / "test_review_queue.jsonl", queue)
    # Do not generate from TEST or publish these data.
    print(f"DEV={len(dev)} legacy TEST={len(test)} TEST review queue={len(queue)}")
    print(f"Synthetic DEV candidates={len(queries)} diagnostic queries={len(diagnostic)}")


if __name__ == "__main__":
    main()
