"""Frozen original predictions, scores and deterministic local extraction."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from nir_project.extraction import configure
from nir_project.pipeline import SPLITS, digest, forbidden, load_split, summarize


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_archived_gold_and_scores(dataset: str) -> None:
    v, _ = configure(parallel=True)
    name = SPLITS[dataset][0]
    source, rows = load_split(dataset)
    assert digest(source) == digest(Path("data/annotations") / f"{name}.jsonl")
    out = Path("results") / name
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    actual = summarize(v, rows, out)
    assert actual["full_including_partial"] == saved["full_including_partial"]
    assert actual["coverage"] == saved["coverage"]


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_local_rules_against_original_predictions(dataset: str) -> None:
    v, p = configure(parallel=True)
    name = SPLITS[dataset][0]
    _, rows = load_split(dataset)
    pred = {r["fragment_id"]: r for r in v.read_jsonl(Path("results") / name / "B3.jsonl")}
    with sqlite3.connect(":memory:") as db:
        v.init(db)
        for row in rows:
            result = p.run_one(db, "B3", row, "offline", forbidden)
            assert result["relations"] == pred[row["fragment_id"]]["relations"]


def replay_cached_llm_predictions(dataset: str, tmp_path: Path) -> None:
    """Replay completed LLM predictions using only the archived request journal."""
    import shutil

    v, p = configure(parallel=True)
    name = SPLITS[dataset][0]
    _, rows = load_split(dataset)
    out = Path("results") / name
    db_path = tmp_path / "state.sqlite"
    shutil.copyfile(out / "state.sqlite", db_path)
    with sqlite3.connect(db_path) as db:
        v.init(db)
        for method in ("B0", "B1", "B2"):
            pred = {r["fragment_id"]: r for r in v.read_jsonl(out / f"{method}.jsonl")}
            for row in rows:
                archived = pred.get(row["fragment_id"], {})
                if archived.get("execution_status") != "completed":
                    continue
                actual = p.run_one(db, method, row, "qwen4-35b-a3b", forbidden)
                assert actual["execution_status"] == "completed"
                assert actual["relations"] == archived["relations"]


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_cached_llm_predictions(dataset: str, tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    subprocess.run(
        [sys.executable, __file__, dataset, str(tmp_path)],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    import sys

    replay_cached_llm_predictions(sys.argv[1], Path(sys.argv[2]))
