import json
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from nir_project.evaluation.run_evaluation import evaluate
from nir_project.extraction.compact import parse, prompt, resource_scores

ROW: dict[str, Any] = {
    "fragment_id": "DEV-EX",
    "doc_id": "source",
    "page": 1,
    "context": "Кладка стены толщиной 51 см",
    "context_locators": [{"quote": "не отправлять"}],
    "text": "Каменщик К-1 наносит рас\xad твор кельмой.",
    "relations": [{"secret": "not for model"}],
}

ITEM: dict[str, Any] = {
    "work": "кладка стены",
    "type": "labor",
    "name": "каменщик",
    "grade": "К-1",
    "quote": "Каменщик К-1",
    "attributes": {"thickness_mm": 51},
}


def response(*items: dict[str, Any]) -> dict[str, Any]:
    return {"finish_reason": "stop", "raw": json.dumps({"items": items}, ensure_ascii=False)}


def test_input_and_dictionaries() -> None:
    for m in ("B0", "B1", "B2"):
        q = prompt(ROW, m)
        assert q.count(ROW["text"]) == 1
        assert "not for model" not in q and "не отправлять" not in q
        assert ('"general":' in q) == (m != "B0")
        assert ('"construction":' in q) == (m == "B2")


def test_repair_without_inventing_resources() -> None:
    result = parse(ROW, response(ITEM))
    assert result["status"] == "ok"
    assert len(result["relations"]) == 1
    rel = result["relations"][0]
    assert rel["resource"]["grade"] is None
    assert rel["work"]["attributes"]["thickness_mm"] == 510
    assert ITEM["grade"] == "К-1"
    assert parse(ROW, response())["status"] == "empty"


def test_recover_source_span_not_invented_quote() -> None:
    valid = dict(ITEM, quote="наносит раствор кельмой")
    out = parse(ROW, response(valid, dict(ITEM, quote="фантазия")))
    assert out["status"] == "partial"
    assert out["relations"][0]["quote"] == "наносит рас\xad твор кельмой"
    assert parse(ROW, {**response(ITEM), "finish_reason": "length"})["status"] == "invalid_response"


def test_grade_range_and_material() -> None:
    row = dict(ROW, text="Каменщик 4–5 разряда")
    rel = parse(row, response(dict(ITEM, grade="4–5", quote=row["text"])))["relations"][0]
    assert rel["resource"]["grade"] == "4–5"
    r = parse(
        ROW,
        response(dict(ITEM, grade="М150", type="material", name="раствор", quote="рас\xad твор")),
    )["relations"][0]
    assert r["resource"]["grade"] is None


def test_resource_metric_separate() -> None:
    gold = {"f": {**ROW, "relations": parse(ROW, response(ITEM))["relations"]}}
    pred = {"f": parse(ROW, response(dict(ITEM, work="другая операция")))}
    assert resource_scores(gold, pred)["tp"] == 1
    assert evaluate(gold, pred)[0]["basic"]["tp"] == 0


def test_recheck_resume_and_429(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = runpy.run_path("scripts/run_dev120_v3.py")
    monkeypatch.setitem(ns["fetch"].__globals__, "ROOT", tmp_path)

    class RateLimitError(Exception):
        status_code = 429

    calls = []

    def send(model: str, text: str, cap: int) -> dict[str, Any]:
        calls.append(text)
        if len(calls) == 1:
            return response()
        if len(calls) == 2:
            raise RateLimitError()
        return response(ITEM)

    with closing(sqlite3.connect(":memory:")) as db:
        ns["init"](db)
        with pytest.raises(ns["PausedError"], match="Rate limit"):
            ns["run_one"](db, "B0", ROW, "m", send)
        assert len(calls) == 2
        recovered = ns["run_one"](db, "B0", ROW, "m", send)
        assert recovered["primary_status"] == "empty"
        assert recovered["status"] == "ok"
        ns["run_one"](db, "B0", ROW, "m", send)
        assert len(calls) == 3
        assert calls[0] != calls[1] and calls[1] == calls[2]


def test_retry_after_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ns = runpy.run_path("scripts/run_dev120_v3.py")
    monkeypatch.setitem(ns["check_limit"].__globals__, "ROOT", tmp_path / "v3")
    old = tmp_path / "dev120_v2_pilot"
    old.mkdir()
    (old / "B0.attempts.jsonl").write_text('{"http_status":429,"retry_after":"3600"}\n')
    with pytest.raises(ns["PausedError"], match="Retry-After"):
        ns["check_limit"]()
    assert ns["next_allowed"]("Sun, 06 Nov 1994 08:49:37 GMT", 0) == 784111777
    assert ns["next_allowed"](None, 0) is None
