"""Show candidates and only explicitly selected local work rows; no numerical experiment."""

import argparse
import json
from pathlib import Path

from nir_project.baseline.local_nlp import extract
from nir_project.data_io import prediction_record
from nir_project.retrieval.bm25 import BM25
from nir_project.retrieval.corpus import load_pages
from nir_project.retrieval.passages import work_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--work-phrase",
        required=True,
        help="Exact local work phrase; not a manually supplied answer",
    )
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    pages = load_pages(Path("data/corpus"), Path("configs/corpus_map.json"))
    for page, _ in BM25(pages).search(args.query, args.k):
        records = []
        for start, end in work_rows(page):
            text = page.text[start:end].strip()
            if args.work_phrase.casefold() not in text.casefold():
                continue
            # Ambiguous layout/end is intentionally left unresolved.
            if len(text) > 500:
                continue
            row = dict(
                fragment_id=f"{page.id}:{start}",
                doc_id=page.doc_id,
                page=page.number,
                text=text,
                context=None,
                text_locator=page.locator(start, start + len(text)),
            )
            records.append(prediction_record(row, extract(row)))
        print(
            json.dumps(
                dict(page_id=page.id, candidates=records, status="candidate only; empty = unknown"),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
