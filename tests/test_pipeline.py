"""Regression tests grouped by behavior."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nir_project._engine.attribute_review import decode
from nir_project._engine.continuations import chain, compatible_tables, resolve_ditto
from nir_project._engine.reconciliation import resolve_item
from nir_project.baseline.gateway import MODELS, Journal, json_answer
from nir_project.baseline.llm_baseline import run_gateway
from nir_project.core import pdf_layout as layout
from nir_project.core.normalization import normalize_unit
from nir_project.core.voting import vote
from nir_project.data_io import Record, read_jsonl


def test_ditto_action_object_and_qualifier() -> None:
    assert resolve_ditto("Подача кирпича", "То же раствора") == "подача раствора"
    assert "120 мм" in resolve_ditto("Кладка перегородок толщиной 65 мм", "То же толщиной 120 мм")
    assert resolve_ditto("Кладка стен", "То же") == "кладка стен"


def test_real_cross_page_ditto() -> None:
    rows = layout.snapshot()["pages"]["SRC.TTK_WALLS:9"]["rows"]
    proofs = [chain("SRC.TTK_WALLS", 9, r) for r in rows]
    assert any(p and any(s["page"] == 8 for s in p["chain"]) for p in proofs)


def test_cross_page_reject_different_table() -> None:
    pages = layout.snapshot()["pages"]
    a = pages["SRC.TTK_WALLS:8"]["rows"][-1]
    b = pages["SRC.TTK_WALLS:9"]["rows"][0]
    assert not compatible_tables(a, {**b, "kind": "unrelated"})


def test_raw_id_resolution_and_ambiguity() -> None:
    w = {"id": "w1", "source_ids": ["W"], "span": 1, "name": "кладка стен"}
    r = {"id": "r1", "source_ids": ["R"], "span": 1, "name": "кирпич", "type": "material"}
    pool = {"works": [w], "resources": [r]}
    i = {"span": 1, "work_id": "W", "resource_id": "R", "type": "material"}
    fixed = resolve_item(i, pool)
    assert fixed is not None
    assert fixed["work"] == w["name"] and fixed["name"] == r["name"]
    assert resolve_item({**i, "resource_id": "missing"}, pool) is None
    assert resolve_item(i, {**pool, "resources": [r, {**r, "id": "r2", "name": "раствор"}]}) is None


def test_attribute_per_id_completeness() -> None:
    v = SimpleNamespace(json_answer=lambda r: json.loads(r["raw"]))
    jobs = [{"index": 0}, {"index": 1}]

    def reply(items: list[Record]) -> Record:
        return {"finish_reason": "stop", "raw": json.dumps({"items": items})}

    assert decode(v, reply([]), jobs) is None
    assert decode(v, reply([{"id": 0, "fields": []}]), jobs) is None
    assert decode(v, reply([{"id": 0, "fields": []}, {"id": 0, "fields": []}]), jobs) is None
    assert decode(v, reply([{"id": 0, "fields": []}, {"id": 1, "fields": []}]), jobs) == {
        0: [],
        1: [],
    }


def test_units_are_not_interchangeable() -> None:
    assert len({normalize_unit(x) for x in ("м", "м2", "м3")}) == 3


def test_attribute_coverage_of_all_fields() -> None:
    v = SimpleNamespace(json_answer=lambda r: json.loads(r["raw"]))
    jobs = [{"index": 3, "fields": ["quantity", "unit"]}]

    def reply(checked: list[str]) -> Record:
        return {
            "finish_reason": "stop",
            "raw": json.dumps({"items": [{"id": 3, "checked": checked, "fields": []}]}),
        }

    assert decode(v, reply(["quantity"]), jobs) is None
    assert decode(v, reply(["quantity", "unit"]), jobs) == {3: []}


def test_recovery_review_does_not_accept_other_resource() -> None:
    from nir_project._engine.adjudication import decode as check

    tasks = [
        {
            "id": 0,
            "span": 1,
            "resource": {"name": "кирпич", "type": "material"},
            "source": {"quote": "Кирпич применяется при кладке."},
        }
    ]
    item = {
        "id": 0,
        "span": 1,
        "status": "linked",
        "work": "кладка",
        "name": "кирпич",
        "type": "material",
        "evidence": "Кирпич применяется при кладке.",
    }

    def reply(x: Record) -> Record:
        return {"raw": json.dumps({"items": [x]}), "finish_reason": "stop"}

    assert check(reply(item), tasks) == [item]
    assert check(reply({**item, "name": "раствор"}), tasks) is None
    assert check(reply({**item, "evidence": "не существует"}), tasks) is None


def test_stage_delta_audit_includes_removed_relationship() -> None:
    from nir_project._engine.operation_frames import edge
    from nir_project._engine.reconciliation import stage_loss_audit

    r = edge("кладка", "кирпич", "material", "Кладка кирпича")
    d = stage_loss_audit({"primary": [r], "review": []})
    assert d[0]["removed"] == [r]


def test_live_mock_and_resume(tmp_path: Path) -> None:
    # Separate process prevents mutations of historical runtime modules from
    # affecting the historical tests in the same pytest process.
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).with_name("pipeline_fixture.py")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(("src", "scripts")), "PYTHONHASHSEED": "0"}
    subprocess.run(
        [sys.executable, str(script), str(tmp_path / "mock.sqlite")], env=env, check=True
    )


def voting_example() -> tuple[Record, Record]:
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
    row, rel = voting_example()
    result = vote(row, {m: {"relations": [copy.deepcopy(rel)]} for m in MODELS[:3]})
    assert result["relations"] is None
    assert result["agreement"] == 3
    assert result["review_status"] == "consensus_draft"
    assert result["proposed_relations"][0]["evidence_locator"]["start"] == 13


def test_conflicting_values_abstain() -> None:
    row, rel = voting_example()
    wrong = copy.deepcopy(rel)
    wrong["resource"]["grade"] = 5
    result = vote(row, {m: {"relations": [rel if i < 2 else wrong]} for i, m in enumerate(MODELS)})
    assert result["proposed_relations"] is None
    assert result["agreement"] == 2


def test_empty_consensus_is_not_gold() -> None:
    row, _ = voting_example()
    result = vote(row, {m: {"relations": []} for m in MODELS})
    assert result["review_status"] == "consensus_empty_needs_review"
    assert result["relations"] is None
    assert result["proposed_relations"] == []


def test_invalid_quote_does_not_vote() -> None:
    row, rel = voting_example()
    rel["quote"] = "not in source"
    result = vote(row, {m: {"relations": [rel]} for m in MODELS})
    assert result["agreement"] == 0


def test_alternative_labels_and_members() -> None:
    row, rel = voting_example()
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
    row, rel = voting_example()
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
    requests = [{"fragment_id": row["fragment_id"], "prompt": "voting_example"}]
    run_gateway([row], requests, path, MODELS[0], sender)
    run_gateway([row], requests, path, MODELS[0], sender)
    assert count == 1
    assert read_jsonl(path)[0]["reasoning_tokens"] == 7


def test_truncated_reply_rejected() -> None:
    with pytest.raises(ValueError):
        json_answer({"raw": '{"relations":[]}', "finish_reason": "length"})


def test_annotation_four_calls_and_resume(tmp_path: Path) -> None:
    from nir_project.core.annotation import run_annotation

    row, rel = voting_example()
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
