"""No API calls: exercise actual launcher pipeline with structured stub replies."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from nir_project._engine.assembly import configure
from nir_project._engine.evaluation_helpers import OLD, validate_source
from nir_project.data_io import Record

v, p = configure(parallel=True)
for r in v.read_jsonl(OLD):
    if r["doc_id"] != "SRC.GESN_2022":
        continue
    row = validate_source(r)
    cs = v.segments(row)
    if len(cs) == 1 and cs[0].get("v195_norm", {}).get("status") == "verified":
        break
else:
    raise AssertionError("no verified fixture")
d = cs[0]["v195_norm"]
row["fragment_id"] = "mock-source-only"
calls: list[Record] = []


def send(model: str, prompt: str, max_tokens: int) -> dict[str, object]:
    obj = json.loads(prompt.rsplit("\n", 1)[-1])
    calls.append(obj)
    if "sources" in obj:
        body = {
            "items": [
                {"id": x["id"], "checked": x["fields"], "fields": []} for x in obj["relations"]
            ]
        }
    elif "tasks" in obj:
        body = {
            "items": [
                {"id": x["id"], "span": x["span"], "status": "unsupported"} for x in obj["tasks"]
            ]
        }
    elif "draft" in obj:
        body = {"add": [], "update": [], "drop": [], "flag": []}
    elif "inventory" in obj:
        body = {
            "items": [
                {
                    "span": 1,
                    "work": d["work_name"],
                    "name": d["resource_name"],
                    "type": d["resource_type"],
                }
            ]
        }
    else:
        body = {
            "works": [{"span": 1, "id": "W1", "name": d["work_name"]}],
            "resources": [
                {"span": 1, "id": "R1", "name": d["resource_name"], "type": d["resource_type"]}
            ],
            "links": [{"work_id": "W1", "resource_id": "R1"}],
        }
    return {
        "raw": json.dumps(body, ensure_ascii=False),
        "finish_reason": "stop",
        "total_tokens": 0,
        "elapsed_seconds": 0,
    }


with sqlite3.connect(Path(sys.argv[1])) as db:
    v.init(db)
    for method in ("B0", "B1", "B2"):
        calls.clear()
        result = p.run_one(db, method, row, "mock", send)
        assert result["execution_status"] == "completed", result.get("v1912_unlinked_pending")
        assert result["relations"] and any("sources" in c for c in calls)
        assert result["v1912_attribute_audit"]
        n = len(calls)
        again = p.run_one(db, method, row, "mock", send)
        assert len(calls) == n, (method, n, len(calls))
        assert again["relations"] == result["relations"]
