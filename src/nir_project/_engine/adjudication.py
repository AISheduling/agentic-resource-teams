"""Bounded review of unlinked resources before the final recovery pass."""

# ruff: noqa: E501  # Literal model prompts and source-pattern contracts.
from __future__ import annotations

import json
import sqlite3
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.reconciliation import entity_pool, owner, resource_same
from nir_project.baseline.gateway import Sender
from nir_project.core.response_json import decode_response
from nir_project.data_io import Record

RULE = (
    "Проверь каждый task в локальной строке. Ресурс может быть грузом, объектом контроля, явным средством, "
    "исполнителем, материалом или нормой. Не создавай отношения из совместной встречаемости. "
    "Для каждого task один ответ: status=linked или unsupported; linked требует work, name, type, span и дословную evidence. "
    "При нескольких независимых работах выбери только подтвержденную данной строкой, иначе unsupported. "
    'Не используй соседние работы. JSON: {"items":[{"id":0,"status":"linked","span":1,"work":"...",'
    '"name":"...","type":"equipment","evidence":"..."}]}. Для unsupported верни id,status,span. '
)


def tasks_for(
    row: Record, chunks: list[Record], result: Record, attempts: list[Record]
) -> list[Record]:
    pool = entity_pool(result, attempts)
    tasks: list[Record] = []
    seen = set()
    for r in pool["resources"]:
        c = next((x for x in chunks if x["span"] == r.get("span")), None)
        if (
            not c
            or c["kind"] == "non_assertion"
            or r.get("type") not in ("labor", "material", "equipment", "norm")
        ):
            continue
        if any(
            owner(row, chunks, x) is c and resource_same(r, x["resource"])
            for x in result.get("relations", [])
        ):
            continue
        mark = (c["span"], r["name"], r["type"], r.get("grade"))
        if mark in seen:
            continue
        seen.add(mark)
        context = {
            k: c[k]
            for k in ("quote", "content", "v1912_continuation", "v195_norm", "work_context")
            if k in c
        }
        local_works = list(
            dict.fromkeys(
                w["name"] for w in pool["works"] if w.get("span") == c["span"] and w.get("name")
            )
        )
        tasks.append(
            dict(
                id=len(tasks),
                span=c["span"],
                resource={k: r[k] for k in ("name", "type", "grade", "mention") if k in r},
                local_works=local_works,
                source=context,
            )
        )
    return tasks


def render(tasks: list[Record]) -> str:
    return RULE + "\n" + json.dumps({"tasks": tasks}, ensure_ascii=False, separators=(",", ":"))


def decode(reply: Record, tasks: list[Record]) -> list[Record] | None:
    if not reply or reply.get("finish_reason") != "stop":
        return None
    try:
        obj, _ = decode_response(reply)
        items = obj["items"]
        expected = {t["id"]: t for t in tasks}
        seen = set()
        if not isinstance(items, list) or len(items) != len(expected):
            return None
        for item in items:
            i = item["id"]
            task = expected[i]
            if (
                type(i) is not int
                or i in seen
                or item["span"] != task["span"]
                or item["status"] not in ("linked", "unsupported")
            ):
                return None
            seen.add(i)
            if item["status"] == "linked":
                evidence = item["evidence"]
                if (
                    not isinstance(evidence, str)
                    or not evidence.strip()
                    or evidence not in task["source"]["quote"]
                ):
                    return None
                if not all(
                    isinstance(item.get(k), str) and item[k].strip()
                    for k in ("work", "name", "type")
                ):
                    return None
                if not resource_same(task["resource"], item):
                    return None
        return items
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def run(
    v: RuntimeNamespace,
    runner: RuntimeNamespace,
    db: sqlite3.Connection,
    method: str,
    row: Record,
    model: str,
    send: Sender,
    result: Record,
    attempts: list[Record],
) -> tuple[list[Record], list[Record], list[Record]]:
    tasks = tasks_for(row, v.segments(row), result, attempts)
    if not tasks:
        return [], [], []

    def fetch(group: list[Record]) -> tuple[Any, Any, Any]:
        ids = [t["id"] for t in group]
        phase = "recovery_v1912_" + "_".join(map(str, ids))
        prompt = render(group)
        if len(prompt.encode()) <= runner.MAX_BYTES - 100:
            for suffix in ("", "_retry"):
                res = runner.bounded_request(
                    db,
                    method,
                    row,
                    phase + suffix,
                    model,
                    send,
                    prompt if not suffix else "Верни все ID.\n" + prompt,
                )
                if res is None:
                    return [], ids, []
                found = decode(res, group)
                if found is not None:
                    # Only accepted links enter the same final source validator.
                    accepted = [
                        {k: x[k] for k in ("work", "name", "type", "span", "evidence")}
                        for x in found
                        if x["status"] == "linked"
                    ]
                    return (
                        [
                            dict(
                                phase="primary_v1912_adjudicated",
                                raw=json.dumps({"items": accepted}, ensure_ascii=False),
                                finish_reason="stop",
                            )
                        ],
                        [],
                        found,
                    )
        if len(group) == 1:
            return [], ids, []
        m = len(group) // 2
        a, b, c = fetch(group[:m])
        x, y, z = fetch(group[m:])
        return a + x, b + y, c + z

    answers = []
    failures = []
    decisions = []
    for i in range(0, len(tasks), 4):
        a, b, c = fetch(tasks[i : i + 4])
        answers += a
        failures += b
        decisions += c
    return answers, failures, decisions
