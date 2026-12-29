"""Offline diagnostic of the new source pass on archived final predictions.

Not a model rerun: the new Inventory/Review prompt is not evaluated here.
The frozen gold is read only after predictions have been transformed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from nir_project._engine.source_consistency import repair
from nir_project._engine.source_rows import enrich
from nir_project.data_io import Record, method_input, read_jsonl
from nir_project.evaluation.metrics import score
from nir_project.extraction import configure
from nir_project.pipeline import METHODS, SPLITS, load_split


def run(dataset: str) -> Record:
    v, _ = configure()
    _, rows = load_split(dataset)
    src = {r["fragment_id"]: method_input(r) for r in rows}
    chunks = {f: enrich(r, v.segments(r)) for f, r in src.items()}
    path = Path("results") / SPLITS[dataset][0]
    all_predictions = {}
    for method in METHODS:
        before = {r["fragment_id"]: r for r in read_jsonl(path / f"{method}.jsonl")}
        if before.keys() != src.keys():
            raise ValueError(f"{dataset} {method}: incomplete archived coverage")
        after = (
            before
            if method == "B3"
            else {f: repair(src[f], chunks[f], r) for f, r in before.items()}
        )
        all_predictions[method] = before, after
    gold = {r["fragment_id"]: r["relations"] for r in rows}
    docs = sorted({r["doc_id"] for r in rows})
    output: Record = {}
    for method, (before, after) in all_predictions.items():

        def metrics(ids: set[str], preds: dict[str, Record]) -> Record:
            g = {f: gold[f] for f in ids}
            p = {f: preds[f]["relations"] for f in ids}
            return {"basic": score(g, p), "strict": score(g, p, True)}

        output[method] = {
            "before": metrics(set(gold), before),
            "after": metrics(set(gold), after),
            "coverage": dict(Counter(r.get("execution_status") for r in before.values())),
            "edits": dict(
                Counter(
                    a["action"]
                    for r in after.values()
                    for a in r.get("source_consistency_audit", [])
                )
            ),
            "by_source": {
                d: {
                    "fragments": len(ids),
                    "gold_relations": sum(len(gold[f]) for f in ids),
                    "before": metrics(ids, before),
                    "after": metrics(ids, after),
                }
                for d in docs
                if (ids := {r["fragment_id"] for r in rows if r["doc_id"] == d})
            },
        }
    return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output already exists; choose a different name")
    report: Record = {
        "provenance": "offline final-prediction postprocessing, no new model calls",
        "datasets": {d: run(d) for d in SPLITS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for dataset, methods in report["datasets"].items():
        print(dataset)
        print(
            f"{'Method':<8} {'Basic before':>14} {'Basic after':>14} "
            f"{'Strict before':>14} {'Strict after':>14}"
        )
        for method, r in methods.items():
            vals = [
                r[stage][metric]["f1"]
                for metric in ("basic", "strict")
                for stage in ("before", "after")
            ]
            print(f"{method:<8} " + " ".join(f"{n:>14.2%}" for n in vals))


if __name__ == "__main__":
    main()
