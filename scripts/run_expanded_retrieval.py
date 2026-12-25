# Run inside the original Colab runtime after the diagnostic notebook.
import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import mlflow
from google.colab import files

from nir_project.retrieval.hybrid import fuse
from nir_project.retrieval.metrics import aggregate


def run_expanded(namespace):
    """Run with explicitly supplied, already built notebook indexes."""
    required = ("bm25", "vector", "cfg", "units", "commit", "params", "hashes")
    if any(var not in namespace for var in required):
        raise RuntimeError("Run the original Colab notebook first to restore its index.")
    bm25, vector, cfg, units, commit, params, hashes = (namespace[var] for var in required)
    qpath = Path("/content/nir_colab/dev_retrieval_expanded.jsonl")
    if not qpath.exists():
        qpath = Path("/content/dev_retrieval_expanded.jsonl")
    if not qpath.exists():
        qpath = Path("dev_retrieval_expanded.jsonl")
    rows = [
        json.loads(line) for line in qpath.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(rows) == 83 and len({q["query_id"] for q in rows}) == 83
    assert len({q["parent_id"] for q in rows}) == 15
    assert sum(q["query_kind"] == "original" for q in rows) == 15
    assert sum(q["query_kind"] == "synthetic" for q in rows) == 68
    unit_ids = {f.id for f in units}
    assert len(unit_ids) == 1798
    assert all(
        q["judgment"] == "partial" and q["relevant"] and set(q["relevant"]) <= unit_ids
        for q in rows
    )
    traces = {method: [] for method in ("bm25", "vector", "hybrid")}
    k = cfg["vector"]["k"]
    candidate_k = cfg["hybrid"]["candidate_k"]
    rrf_k = cfg["hybrid"]["rrf_k"]
    cutoffs = cfg["vector"]["cutoffs"]

    for i, q in enumerate(rows, 1):
        start = time.perf_counter()
        b = bm25.search(q["query"], candidate_k)
        btime = time.perf_counter() - start
        start = time.perf_counter()
        v = vector.search(q["query"], candidate_k)
        vtime = time.perf_counter() - start
        start = time.perf_counter()
        h = fuse([b, v], k, rrf_k)
        htime = time.perf_counter() - start
        for name, ranking, seconds in (
            ("bm25", b[:k], btime),
            ("vector", v[:k], vtime),
            ("hybrid", h, btime + vtime + htime),
        ):
            traces[name].append(
                dict(
                    query_id=q["query_id"],
                    parent_id=q["parent_id"],
                    query_kind=q["query_kind"],
                    judgment=q["judgment"],
                    relevant=q["relevant"],
                    found=[f.id for f, _ in ranking],
                    hits=[dict(id=f.id, score=float(s)) for f, s in ranking],
                    seconds=seconds,
                )
            )
        if i % 10 == 0 or i == len(rows):
            print(f"Queries: {i}/{len(rows)}", flush=True)

    out = Path("/content/nir_colab_expanded_results")
    out.mkdir(exist_ok=True)
    new_hashes = {
        **hashes,
        "dev_retrieval_expanded.jsonl": hashlib.sha256(qpath.read_bytes()).hexdigest(),
    }
    mlflow.set_tracking_uri("sqlite:////content/nir_colab_expanded_results/mlflow.db")
    experiment = "nir-retrieval-expanded-dev"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(out / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    for method, trace in traces.items():
        overall = aggregate(trace, cutoffs)
        subsets = {
            kind: aggregate([r for r in trace if r["query_kind"] == kind], cutoffs)
            for kind in ("original", "synthetic")
        }
        grouped = defaultdict(list)
        for r in trace:
            grouped[r["parent_id"]].append(r)
        per_parent = {parent: aggregate(rr, cutoffs) for parent, rr in grouped.items()}
        metric_keys = [key for key in overall if key.startswith("known_") and "_n@" not in key]
        macro = {
            key: sum(m[key] for m in per_parent.values()) / len(per_parent) for key in metric_keys
        }
        log_metrics = {**overall, **{f"parent_macro_{k}": v for k, v in macro.items()}}
        for kind, m in subsets.items():
            log_metrics.update({f"{kind}_{k}": v for k, v in m.items()})
        run_params = {
            **params,
            "method": method,
            "query_count": len(rows),
            "parent_count": len(grouped),
            "qrels": "partial_source_evidence",
            "protocol": "expanded_dev_shared_index",
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "top_k": k,
            "bm25_k1": cfg["bm25"]["k1"],
            "bm25_b": cfg["bm25"]["b"],
        }
        with mlflow.start_run(run_name=f"{method}_expanded_dev") as run:
            mlflow.set_tags(
                dict(
                    stage="expanded_dev",
                    dataset="dev-partial-83",
                    method=method,
                    commit=commit,
                    pr="2",
                )
            )
            mlflow.log_params(run_params)
            mlflow.log_metrics(
                {key.replace("@", "_at_"): value for key, value in log_metrics.items()}
            )
            report = dict(
                run_id=run.info.run_id,
                commit=commit,
                method=method,
                params=run_params,
                metrics=overall,
                metrics_by_query_kind=subsets,
                metrics_parent_macro=macro,
                metrics_by_parent=per_parent,
                hashes=new_hashes,
                queries=trace,
                note=(
                    "83 queries from 15 DEV parents; partial known relevance, not TEST. "
                    "Rankings reused from top-20; timing is not an independent benchmark."
                ),
            )
            dest = out / f"{method}_expanded_dev.json"
            dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(dest))
            print(
                method,
                "known Recall@5",
                round(overall["known_recall@5"], 4),
                "known Recall@10",
                round(overall["known_recall@10"], 4),
                "parent-macro Recall@5",
                round(macro["known_recall@5"], 4),
                "run ID",
                run.info.run_id,
                flush=True,
            )
    shutil.copyfile(qpath, out / qpath.name)
    archive = shutil.make_archive("/content/nir_colab_expanded_results", "zip", out)
    files.download(archive)


if __name__ == "__main__":
    run_expanded(globals())
