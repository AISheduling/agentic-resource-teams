"""Run diagnostic retrieval, logging config, trace, manifest and metrics in MLflow."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import mlflow
import yaml

from nir_project.config import load_settings
from nir_project.data_io import read_jsonl
from nir_project.retrieval.bm25 import BM25
from nir_project.retrieval.corpus import Fragment, Page, load_pages
from nir_project.retrieval.passages import split_page

def main() -> None:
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
    pages = load_pages(
        Path(cfg["corpus"]),
        Path(cfg["corpus_map"]),
    )
    unit = cfg.get("unit", "page")
    search_units: list[Page | Fragment]
    if unit == "fragment":
        search_units = []
        for page in pages:    
            search_units.extend(split_page(page))
    elif unit == "page":
        search_units = list(pages)
    else:
        raise ValueError(f"Unknown retrieval unit: {unit}")
    index = BM25(search_units, cfg["k1"], cfg["b"])
    index_seconds = time.perf_counter() - started
    queries = read_jsonl(Path(cfg["queries"]))
    unit_ids = {item.id for item in search_units}
    trace = []
    for q in queries:
        relevant = set(q["relevant"])
        if not relevant or not relevant <= unit_ids:
            raise ValueError(f"invalid known relevance: {q['query_id']}")
        hits = index.search(q["query"], cfg["k"])
        found = [item.id for item, _ in hits]
        trace.append(
            dict(
                query_id=q["query_id"],
                found=found,
                known_relevant=sorted(relevant),
                known_recall=len(relevant.intersection(found)) / len(relevant),
            )
        )
    if not trace:
        raise ValueError("empty query set")
    # With incomplete judgments, unjudged hits are not false positives.
    metrics = dict(
        known_recall=sum(r["known_recall"] for r in trace) / len(trace),
        index_seconds=index_seconds,
        elapsed_seconds=time.perf_counter() - started,
    )
    files = [a.config, Path(cfg["queries"]), Path(cfg["corpus_map"])]
    files += [Path(cfg["corpus"], f) for f in json.loads(files[2].read_text()).values()]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run(run_name="retrieval-bm25-dev") as run:
        mlflow.set_tags(
            dict(
                stage=cfg["stage"],
                dataset=cfg["dataset"],
                model_family="BM25",
                pr=a.pr,
                commit=commit,
            )
        )
        mlflow.log_params(
            dict(
                k=cfg["k"],
                k1=cfg["k1"],
                b=cfg["b"],
                seed=settings.seed,
                unit=unit,
            )
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(a.config))
        report = dict(
            run_id=run.info.run_id,
            commit=commit,
            config=str(a.config),
            seed=settings.seed,
            metrics=metrics,
            queries=trace,
            hashes=hashes,
            note="Partial judgments; not a final benchmark; no precision claim.",
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(a.output))
        print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
