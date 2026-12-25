import json
import runpy
import sqlite3


def test_v4_new_api_calls_and_resume():
    v = runpy.run_path("scripts/run_dev120_v4.py")
    db = sqlite3.connect(":memory:")
    v["init"](db)
    row = {
        "fragment_id": "DEV-X",
        "text": "Описание. Окраска двери кистью.",
        "relations": [{"secret": "never-send"}],
    }
    calls = []

    def send(model, text, cap):
        calls.append(text)
        items = (
            []
            if len(calls) == 1
            else [{"span": 2, "name": "кисть", "type": "equipment", "work": "окраска двери"}]
        )
        return dict(raw=json.dumps(dict(items=items)), finish_reason="stop")

    for _ in range(2):
        result = v["run_one"](db, "B0", row, "test", send)
        assert result["relations"][0]["quote"] == "Окраска двери кистью."
        assert result["primary_status"] == "empty"
    assert len(calls) == 2 and calls[0] != calls[1]
    assert all("never-send" not in p for p in calls)
    db.close()


def test_v4_rejects_bad_span():
    v = runpy.run_path("scripts/run_dev120_v4.py")
    row = {"fragment_id": "DEV-X", "text": "Окраска двери кистью."}
    raw = json.dumps(
        {"items": [{"span": 0, "name": "кисть", "type": "equipment", "work": "окраска двери"}]}
    )
    assert v["parse"](row, dict(raw=raw, finish_reason="stop"))["status"] == "invalid_response"
