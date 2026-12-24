import copy
import json
from pathlib import Path

import pytest

from nir_project.baseline.gateway import MODELS, Journal, json_answer
from nir_project.baseline.llm_baseline import run_gateway
from nir_project.data_io import Record, read_jsonl
from nir_project.extraction.voting import vote


def example() -> tuple[Record, Record]:
    text = "Кладка стен. Каменщик 4 разряда."
    row = {
        "fragment_id": "DEV-AUTO-001",
        "text": text,
        "relations": None,
        "doc_id": "doc",
        "page": 1,
        "text_locator": {
            "doc_id": "doc",
            "page": 1,
            "start": 0,
            "end": len(text),
            "offset_basis": "whitespace_normalized_page",
            "quote": text,
        },
    }
    relation: Record = {
        "work": {"name": "кладка стен", "quantity": None, "unit": None, "attributes": {}},
        "relation": "requires_labor",
        "resource": {
            "name": "каменщик",
            "type": "labor",
            "grade": 4,
            "count": None,
            "quantity": None,
            "unit": None,
            "per_quantity": None,
            "per_unit": None,
        },
        "quote": "Каменщик 4 разряда.",
        "conditions": None,
        "variant_id": None,
    }
    return row, relation


def test_three_of_four_agree() -> None:
    row, rel = example()
    result = vote(row, {m: {"relations": [copy.deepcopy(rel)]} for m in MODELS[:3]})
    assert result["relations"] is None
    assert result["agreement"] == 3
    assert result["review_status"] == "consensus_draft"
    assert result["proposed_relations"][0]["evidence_locator"]["start"] == 13


def test_conflicting_values_abstain() -> None:
    row, rel = example()
    wrong = copy.deepcopy(rel)
    wrong["resource"]["grade"] = 5
    result = vote(row, {m: {"relations": [rel if i < 2 else wrong]} for i, m in enumerate(MODELS)})
    assert result["proposed_relations"] is None
    assert result["agreement"] == 2


def test_empty_consensus_is_not_gold() -> None:
    row, _ = example()
    result = vote(row, {m: {"relations": []} for m in MODELS})
    assert result["review_status"] == "consensus_empty_needs_review"
    assert result["relations"] is None
    assert result["proposed_relations"] == []


def test_invalid_quote_does_not_vote() -> None:
    row, rel = example()
    rel["quote"] = "not in source"
    result = vote(row, {m: {"relations": [rel]} for m in MODELS})
    assert result["agreement"] == 0


def test_alternative_labels_and_members() -> None:
    row, rel = example()
    grouped = copy.deepcopy(rel)
    grouped["variant_id"] = "V1"
    same = copy.deepcopy(grouped)
    same["variant_id"] = "V9"
    result = vote(
        row,
        {
            MODELS[0]: {"relations": [grouped]},
            MODELS[1]: {"relations": [same]},
            MODELS[2]: {"relations": [same]},
            MODELS[3]: {"relations": [rel]},
        },
    )
    assert result["agreement"] == 3


def test_journal_resume_rejects_changed_protocol(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    journal = Journal(path, {"model": "a"})
    journal.append("a", {"raw": "ok"})
    assert Journal(path, {"model": "a"}).rows["a"]["raw"] == "ok"
    with pytest.raises(ValueError):
        Journal(path, {"model": "b"})


def test_gateway_resume_and_cost(tmp_path: Path) -> None:
    row, rel = example()
    count = 0

    def sender(model: str, prompt: str, max_tokens: int) -> Record:
        nonlocal count
        count += 1
        return {
            "raw": json.dumps({"relations": [rel]}, ensure_ascii=False),
            "finish_reason": "stop",
            "reasoning_tokens": 7,
            "total_tokens": 42,
        }

    path = tmp_path / "pred.jsonl"
    requests = [{"fragment_id": row["fragment_id"], "prompt": "example"}]
    run_gateway([row], requests, path, MODELS[0], sender)
    run_gateway([row], requests, path, MODELS[0], sender)
    assert count == 1
    assert read_jsonl(path)[0]["reasoning_tokens"] == 7


def test_truncated_reply_rejected() -> None:
    with pytest.raises(ValueError):
        json_answer({"raw": '{"relations":[]}', "finish_reason": "length"})


def test_annotation_four_calls_and_resume(tmp_path: Path) -> None:
    import runpy

    run_annotation = runpy.run_path("scripts/annotate_dev.py")["run_annotation"]
    row, rel = example()
    seen = []

    def sender(model: str, prompt: str, max_tokens: int) -> Record:
        seen.append(model)
        assert "Каменщик" in prompt
        return {
            "raw": json.dumps({"relations": [rel]}, ensure_ascii=False),
            "finish_reason": "stop",
            "total_tokens": 15,
        }

    journal = tmp_path / "annotation.jsonl"
    result = run_annotation([row], journal, sender)
    assert seen == list(MODELS)
    assert result[0]["agreement"] == 4
    assert result[0]["relations"] is None
    assert run_annotation([row], journal, sender) == result
    assert len(seen) == 4
