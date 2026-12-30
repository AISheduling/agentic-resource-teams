"""Frozen original predictions, scores and deterministic local extraction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from nir_project.data_io import Record, write_jsonl
from nir_project.extraction import configure
from nir_project.pipeline import SPLITS, digest, forbidden, load_split, summarize

# Derived from the archived B3.jsonl files, never from predictions under test.
# Hash only relations by fragment ID (including their order), ignoring timing.
B3_RELATIONS_SHA256 = {
    "DEV120": "8c629872ecd7189768b3b2e5d78976c0ade8f42015b31ef2f423de54f6589dac",
    "TEST40": "7d3695f650c6ca968c816619ff4c3f5ad713cf57994b575bf97e532d9534fd52",
}


def assert_b3_relations(dataset: str, predictions: list[Record]) -> None:
    by_id = {r["fragment_id"]: r["relations"] for r in predictions}
    serialized = json.dumps(by_id, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(serialized.encode()).hexdigest() == B3_RELATIONS_SHA256[dataset]


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_frozen_annotations(dataset: str) -> None:
    source, _ = load_split(dataset)
    assert digest(source) == digest(Path("data/annotations") / source.name)


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_archived_gold_and_scores(dataset: str, archive_dir: Path) -> None:
    v, _ = configure(parallel=True)
    _, rows = load_split(dataset)
    assert_b3_relations(dataset, list(v.read_jsonl(archive_dir / "B3.jsonl")))
    saved = json.loads((archive_dir / "metrics.json").read_text(encoding="utf-8"))
    actual = summarize(v, rows, archive_dir)
    assert actual["full_including_partial"] == saved["full_including_partial"]
    assert actual["coverage"] == saved["coverage"]


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_local_rules_against_original_predictions(dataset: str, tmp_path: Path) -> None:
    """Verify every B3 relation in a clean clone, with no network or private archive."""
    v, p = configure(parallel=True)
    _, rows = load_split(dataset)
    predictions: list[Record] = []
    with sqlite3.connect(":memory:") as db:
        v.init(db)
        for row in rows:
            result = p.run_one(db, "B3", row, "offline", forbidden)
            assert result["execution_status"] == "completed"
            assert result["fragment_id"] == row["fragment_id"]
            predictions.append(result)
    assert_b3_relations(dataset, predictions)
    write_jsonl(tmp_path / "B3.jsonl", predictions)
    summary = summarize(v, rows, tmp_path)
    assert summary["coverage"]["B3"]["completed"] == len(rows)
    assert summary["full_including_partial"] == summary["common_completed"]


def replay_cached_llm_predictions(dataset: str, tmp_path: Path, out: Path) -> None:
    """Replay completed LLM predictions using only the archived request journal."""
    import shutil

    v, p = configure(parallel=True)
    _, rows = load_split(dataset)
    db_path = tmp_path / "state.sqlite"
    shutil.copyfile(out / "state.sqlite", db_path)
    with sqlite3.connect(db_path) as db:
        v.init(db)
        for method in ("B0", "B1", "B2"):
            pred = {r["fragment_id"]: r for r in v.read_jsonl(out / f"{method}.jsonl")}
            assert set(pred) == {row["fragment_id"] for row in rows}
            assert any(r["execution_status"] == "completed" for r in pred.values())
            for row in rows:
                archived = pred[row["fragment_id"]]
                if archived.get("execution_status") != "completed":
                    continue
                actual = p.run_one(db, method, row, "qwen4-35b-a3b", forbidden)
                assert actual["execution_status"] == "completed"
                assert actual["relations"] == archived["relations"]


@pytest.mark.parametrize("dataset", list(SPLITS))
def test_cached_llm_predictions(dataset: str, tmp_path: Path, archive_dir: Path) -> None:
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1")
    subprocess.run(
        [sys.executable, __file__, dataset, str(tmp_path), str(archive_dir)],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    import sys

    replay_cached_llm_predictions(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
