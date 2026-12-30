"""Recompute the original evaluator results from saved predictions without API calls."""

import argparse
import json
from pathlib import Path

from nir_project.extraction import configure
from nir_project.pipeline import SPLITS, load_split, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SPLITS, required=True)
    parser.add_argument("--run")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    v, _ = configure(parallel=True)
    _, rows = load_split(args.dataset)
    out = Path("results") / SPLITS[args.dataset][0]
    if args.run:
        out = out / "runs" / args.run
    report = summarize(v, rows, out)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    for method, metrics in report["full_including_partial"].items():
        c = report["coverage"][method]
        print(
            f"{method}: {c['completed']}/{len(rows)} completed; "
            f"Basic={metrics['basic']['f1']:.6f}; Strict={metrics['strict']['f1']:.6f}"
        )
    print("Paired completed:", len(report["common_fragment_ids"]))


if __name__ == "__main__":
    main()
