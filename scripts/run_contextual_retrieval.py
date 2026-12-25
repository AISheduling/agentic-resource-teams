"""DEV-only contextual lexical retrieval; source-only titles and weighted rank fusion."""

import argparse
import collections
import dataclasses
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--grid", action="store_true", help="Repeat all nine DEV parameter settings"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "src"))
    from nir_project.data_io import read_jsonl
    from nir_project.retrieval.bm25 import BM25
    from nir_project.retrieval.corpus import load_pages
    from nir_project.retrieval.metrics import aggregate
    from nir_project.retrieval.passages import SEGMENTATION_VERSION, split_page

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    mapping = json.loads((root / "configs/corpus_map.json").read_text(encoding="utf-8"))
    snapshot = json.loads((root / "configs/source_snapshot.json").read_text(encoding="utf-8"))
    data_hashes = {}
    for filename in mapping.values():
        path = "data/corpus/" + filename
        data_hashes[path] = sha(root / path)
        assert data_hashes[path] == snapshot["files"][path], path
    if (root / "source_commit.txt").exists():
        commit = (root / "source_commit.txt").read_text().strip()
    else:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    pages = load_pages(root / "data/corpus", root / "configs/corpus_map.json")
    fragments = [f for p in pages for f in split_page(p)]
    queries = read_jsonl(args.input)
    assert len({q["query_id"] for q in queries}) == len(queries)
    ids = {f.id for f in fragments}
    assert all(
        q["judgment"] == "partial" and q["relevant"] and set(q["relevant"]) <= ids for q in queries
    )
    # Derive headings solely from source pages, never from annotations or query text.
    headings = {}
    current = {}
    for p in pages:
        t = p.text
        if p.number == 1:
            m = re.search(
                r"(?:ТЕХНОЛОГИЧЕСКАЯ КАРТА(?: \(ТТК\))? |^)"
                r"(КИРПИЧНАЯ КЛАДКА[^0-9]+?)(?=\s+(?:Типовая|1\s+ОБЩИЕ|I\.\s+Область))",
                t,
            )
            if m:
                current[p.doc_id] = m[1]
            elif p.doc_id == "SRC.GESN_2022":
                current[p.doc_id] = "Конструкции из кирпича и блоков"
            elif p.doc_id == "SRC.PROFSTD_MASON":
                current[p.doc_id] = "Профессиональный стандарт каменщик"
            else:
                current[p.doc_id] = ""
            if p.doc_id == "SRC.TK_INNER_380":
                m = re.search(r"кирпичных внутренних стен толщиной \d+\s*мм", t, re.I)
                if m:
                    current[p.doc_id] += " " + m[0]
        m = re.match(r"^\d+\s+(Кладка .+?)\s+1\s+(?:Назначение|Область)", t)
        if m:
            current[p.doc_id] = m[1]
        headings[p.doc_id, p.number] = current[p.doc_id]

    def norm(t, n):
        t = t.lower().replace("ё", "е")
        t = re.sub(r"\xad\s*", "", t)
        t = re.sub(
            r"(\d+(?:[,.]\d+)?)\s*(мм|см)\b",
            lambda m: f"{float(m[1].replace(',', '.')) * (10 if m[2] == 'см' else 1):g} мм",
            t,
        )
        return " ".join(
            w[:n] if re.fullmatch(r"[а-я]{" + str(n + 1) + r",}", w) else w
            for w in re.findall(r"[\w]+", t)
        )

    settings = (4, 5, 6) if args.grid else (6,)
    variants = []
    selected = None
    for n in settings:
        start = time.perf_counter()
        fs = [
            dataclasses.replace(f, text=norm(headings[f.doc_id, f.page] + " " + f.text, n))
            for f in fragments
        ]
        ps = [
            dataclasses.replace(p, text=norm(headings[p.doc_id, p.number] + " " + p.text, n))
            for p in pages
        ]
        ix, pg = BM25(fs), BM25(ps)
        index_seconds = time.perf_counter() - start
        weights = (0.5, 1, 2) if args.grid else (2,)
        traces = collections.defaultdict(list)
        for q in queries:
            start = time.perf_counter()
            qq = norm(q["query"], n)
            ranked = ix.search(qq, 100)
            pr = {p.id: i for i, (p, _) in enumerate(pg.search(qq, 40), 1)}
            for weight in weights:
                found = sorted(
                    enumerate(ranked, 1),
                    key=lambda e: (
                        -(
                            1 / (60 + e[0])
                            + weight / (60 + pr.get(f"{e[1][0].doc_id}:p{e[1][0].page}", 1000))
                        )
                    ),
                )
                traces[weight].append(
                    dict(
                        query_id=q["query_id"],
                        parent_id=q["parent_id"],
                        query_kind=q["query_kind"],
                        found=[e[1][0].id for e in found[:10]],
                        relevant=q["relevant"],
                        judgment="partial",
                    )
                )
        for weight, tr in traces.items():
            metrics = aggregate(tr, [1, 5, 10])
            variants.append(dict(prefix_length=n, page_weight=weight, metrics=metrics))
            print(n, weight, metrics["known_recall@5"], metrics["known_recall@10"], flush=True)
            if n == 6 and weight == 2:
                selected = (tr, metrics, index_seconds)
    assert selected is not None
    trace, metrics, index_seconds = selected
    by_parent = collections.defaultdict(list)
    for r in trace:
        by_parent[r["parent_id"]].append(r)
    groups = {p: aggregate(rr, [1, 5, 10]) for p, rr in by_parent.items()}
    macro = {
        k: sum(m[k] for m in groups.values()) / len(groups)
        for k in metrics
        if k.startswith("known_") and "_n@" not in k
    }
    by_kind = {
        k: aggregate([r for r in trace if r["query_kind"] == k], [1, 5, 10])
        for k in ("original", "synthetic")
    }
    report = dict(
        method="S3_contextual_lexical_page_fragment_fusion",
        stage="DEV_exploratory_tuning",
        commit=commit,
        config=dict(
            prefix_length=6,
            page_weight=2,
            fragment_weight=1,
            rrf_k=60,
            fragment_candidates=100,
            page_candidates=40,
            missing_page_rank=1000,
            segmentation=SEGMENTATION_VERSION,
        ),
        metrics=metrics,
        metrics_parent_macro=macro,
        metrics_by_query_kind=by_kind,
        metrics_by_parent=groups,
        grid=variants,
        queries=trace,
        query_count=len(queries),
        parent_count=len(by_parent),
        indexed_units=len(fragments),
        index_seconds=index_seconds,
        platform=platform.platform(),
        python=platform.python_version(),
        hashes={
            **data_hashes,
            "queries": sha(args.input),
            "runner": sha(__file__),
            **{
                f"code/{name}": sha(root / "src/nir_project/retrieval" / name)
                for name in ("bm25.py", "corpus.py", "passages.py", "metrics.py")
            },
        },
        note=(
            "Partial known relevance. Parameters selected on the same DEV data; "
            "not independent test or proof of generalization. Lexical page/fragment fusion "
            "is distinct from S2 vector+BM25 RRF. Context derived without gold."
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
