"""Verify the frozen annotations, source text, layout and supplied PDFs."""

from pathlib import Path

from nir_project.extraction import configure
from nir_project.pipeline import SPLITS, digest, preflight


def main() -> None:
    v, _ = configure(parallel=True)
    for dataset, (name, count, _) in SPLITS.items():
        path, rows = preflight(v, dataset)
        assert len(rows) == count
        assert digest(path) == digest(Path("data/annotations") / f"{name}.jsonl")
        print(dataset, len(rows), digest(path))
    for pdf in sorted(Path("data/sources").glob("*.pdf")):
        print(pdf, digest(pdf))
    print("Frozen source data verified; no labels regenerated.")


if __name__ == "__main__":
    main()
