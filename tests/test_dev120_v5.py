import json
import runpy
import sqlite3
from typing import Any

V = runpy.run_path("scripts/run_dev120_v5.py")
ROW = {
    "fragment_id": "DEV-X",
    "text": "Подготовка. Монтаж выполнен подъёмником.",
    "relations": [{"secret": "hidden-label"}],
}


def test_core_prompt() -> None:
    for method in ["B0", "B1", "B2"]:
        for review in (True, False):
            q = V["prompt"](ROW, method, review)
            assert "hidden-label" not in q
            assert ('"general":' in q) == (method != "B0")
            assert ('"construction":' in q) == (method == "B2")
            assert "variant_id" not in q and "work_quantity" not in q
            assert json.loads(q.splitlines()[-1])["spans"]["2"] == "Монтаж выполнен подъёмником."
    assert "target_norm_code" in V["prompt"](dict(ROW, target_norm_code="XX"), "B0")
    assert V["ROOT"].name == "dev120_v5"


def test_v5_fresh_then_resume() -> None:
    db = sqlite3.connect(":memory:")
    V["init"](db)
    calls: list[str] = []

    def send(model: str, text: str, cap: int) -> dict[str, Any]:
        calls.append(text)
        items = (
            []
            if len(calls) == 1
            else [{"span": 2, "name": "подъёмник", "type": "equipment", "work": "монтаж"}]
        )
        return dict(raw=json.dumps(dict(items=items)), finish_reason="stop")

    for _ in range(2):
        result = V["run_one"](db, "B0", ROW, "test", send)
        assert result["relations"][0]["quote"] == "Монтаж выполнен подъёмником."
        assert result["primary_status"] == "empty"
    assert len(calls) == 2 and calls[0] != calls[1]
    db.close()


def test_v5_truncation_not_empty() -> None:
    assert (
        V["parse"](ROW, dict(raw='{"items":[]}', finish_reason="length"))["status"]
        == "invalid_response"
    )
