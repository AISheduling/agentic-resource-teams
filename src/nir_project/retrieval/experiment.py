"""Compare search methods on identical frozen inputs; log each experiment in MLflow."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import yaml

from nir_project.config import load_settings
from nir_project.data_io import read_jsonl
from nir_project.retrieval.corpus import Fragment, load_pages
from nir_project.retrieval.index import SearchUnit, build_index
from nir_project.retrieval.metrics import aggregate
from nir_project.retrieval.passages import SEGMENTATION_VERSION, split_page


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pr", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise SystemExit("Commit tracked changes before running a numerical experiment")
    settings = load_settings()
    started = time.perf_counter()
    pages = load_pages(Path(cfg["corpus"]), Path(cfg["corpus_map"]))
    page_by_id = {page.id: page for page in pages}
    unit = cfg["unit"]
    units: list[SearchUnit] = []
    if unit == "fragment":
        for page in pages:
            units.extend(split_page(page))
    elif unit == "page":
        units = list(pages)
    else:
        raise ValueError(f"Unknown retrieval unit: {unit}")
    unit_ids = {item.id for item in units}
    cutoffs = sorted(set(cfg.get("cutoffs", [1, cfg["k"]])))
    if min(cutoffs) <= 0 or max(cutoffs) != cfg["k"]:
        raise ValueError("k must equal largest positive cutoff")
    queries = read_jsonl(Path(cfg["queries"]))
    if not queries or len({q["query_id"] for q in queries}) != len(queries):
        raise ValueError("empty or duplicate query IDs")
    for q in queries:
        relevant = set(q["relevant"])
        if not relevant <= unit_ids:
            raise ValueError(f"invalid relevance IDs: {q['query_id']}")
        if (q.get("judgment") == "no_answer") != (not relevant):
            raise ValueError(f"invalid judgments: {q['query_id']}")
    files = [a.config, Path(cfg["queries"]), Path(cfg["corpus_map"]), Path("uv.lock")]
    mapping = json.loads(files[2].read_text(encoding="utf-8"))
    files += [Path(cfg["corpus"], f) for f in mapping.values()]
    hashes = {str(path): hash_file(path) for path in files}
    snapshot = json.loads(Path("configs/source_snapshot.json").read_text(encoding="utf-8"))
    for filename in mapping.values():
        path = Path(cfg["corpus"], filename)
        if hash_file(path) != snapshot["files"][f"data/corpus/{filename}"]:
            raise ValueError(f"snapshot mismatch: {path}")
    preprocessing_seconds = time.perf_counter() - started
    index_start = time.perf_counter()
    index, params = build_index(cfg, units)
    index_seconds = time.perf_counter() - index_start
    trace = []
    for q in queries:
        start = time.perf_counter()
        hits = index.search(q["query"], cfg["k"])
        elapsed = time.perf_counter() - start
        locations = []
        for item, score in hits:
            if isinstance(item, Fragment):
                page = page_by_id[f"{item.doc_id}:p{item.page}"]
                location = page.locator(item.start, item.end)
            else:
                location = item.locator(0, len(item.text)) if item.text else {}
            # Trace locators are private; omit full quotation.
            location.pop("quote", None)
            locations.append({"id": item.id, "score": score, "locator": location})
        trace.append(
            dict(
                query_id=q["query_id"],
                found=[item.id for item, _ in hits],
                relevant=q["relevant"],
                judgment=q["judgment"],
                hits=locations,
                seconds=elapsed,
            )
        )
    metrics = aggregate(trace, cutoffs)
    metrics.update(
        preprocessing_seconds=preprocessing_seconds,
        index_seconds=index_seconds,
        search_seconds=sum(row["seconds"] for row in trace),
        elapsed_seconds=time.perf_counter() - started,
        queries=float(len(trace)),
        indexed_units=float(len(units)),
    )
    params.update(
        seed=settings.seed,
        unit=unit,
        k=cfg["k"],
        cutoffs=str(cutoffs),
        segmentation=SEGMENTATION_VERSION if unit == "fragment" else "page",
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=importlib.metadata.version("numpy"),
        unit_manifest_sha256=hashlib.sha256(
            json.dumps([item.id for item in units]).encode()
        ).hexdigest(),
    )
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name=f"retrieval-{cfg['method']}-{cfg['dataset']}") as run:
        mlflow.set_tags(
            dict(
                stage=cfg["stage"],
                dataset=cfg["dataset"],
                model_family=cfg["method"],
                pr=a.pr,
                commit=commit,
            )
        )
        mlflow.log_params(params)
        mlflow.log_metrics({name.replace("@", "_at_"): value for name, value in metrics.items()})
        mlflow.log_artifact(str(a.config))
        report = dict(
            run_id=run.info.run_id,
            commit=commit,
            config=str(a.config),
            seed=settings.seed,
            params=params,
            metrics=metrics,
            queries=trace,
            hashes=hashes,
            note="Partial judgments: known recall/MRR; precision lower bound, not final quality.",
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(a.output))
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
