"""End-to-end diagnostic: query -> local fragments -> classical candidate records."""

import argparse
import json
import re
from pathlib import Path

import yaml

from nir_project.baseline.llm_baseline import prepare
from nir_project.baseline.local_nlp import extract
from nir_project.data_io import Record, prediction_record, write_jsonl
from nir_project.extraction.prepare_dataset import prepare_row
from nir_project.retrieval.corpus import Fragment, load_pages
from nir_project.retrieval.index import SearchUnit, build_index
from nir_project.retrieval.passages import split_page


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/retrieval/bm25.yaml"))
    p.add_argument("--query", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--target-norm-code")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--llm-requests", type=Path)
    p.add_argument("--llm-method", choices=["B0", "B1", "B2"], default="B0")
    args = p.parse_args()
    if args.target_norm_code and not re.fullmatch(
        r"\d{2}-\d{2}-\d{3}-\d{2}", args.target_norm_code
    ):
        p.error("invalid norm code")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    pages = load_pages(Path(cfg["corpus"]), Path(cfg["corpus_map"]))
    units: list[SearchUnit] = [f for page in pages for f in split_page(page)]
    index, params = build_index(cfg, units)
    trace: list[Record] = []
    inputs: list[Record] = []
    for item, score in index.search(args.query, args.k):
        row = dict(
            fragment_id=item.id,
            doc_id=item.doc_id,
            page=item.page if isinstance(item, Fragment) else item.number,
            text=item.text.strip(),
            relations=[],
            context=f"целевой столбец {args.target_norm_code}" if args.target_norm_code else None,
        )
        try:
            if row["doc_id"] == "SRC.GESN_2022" and not args.target_norm_code:
                raise ValueError("norm column not specified; unknown")
            row = prepare_row(row, pages)
            inputs.append(row)
            answer = prediction_record(row, extract(row))
            trace.append(
                dict(
                    **answer,
                    score=score,
                    status="unverified_candidate" if answer["relations"] else "unknown",
                )
            )
        except (ValueError, KeyError, TypeError) as exc:
            trace.append(
                dict(
                    fragment_id=item.id,
                    score=score,
                    relations=[],
                    status="unknown",
                    reason=str(exc),
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                query=args.query,
                method=cfg["method"],
                params=params,
                trace=trace,
                note="Diagnostic illustration, not a measured benchmark or confirmed relations.",
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.llm_requests:
        write_jsonl(args.llm_requests, prepare(inputs, args.llm_method))


if __name__ == "__main__":
    main()
