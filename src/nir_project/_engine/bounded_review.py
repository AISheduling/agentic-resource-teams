"""Partition only over-budget Review requests; keep IDs, evidence and alternatives."""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
from collections.abc import Callable

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

KEYS = ("add", "update", "drop", "flag")
MARGIN = 512  # Leave room for the existing JSON format retry.


def dump(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def partition(text: str, max_bytes: int) -> list[tuple[str, Record]] | None:
    """Return fitting subrequests or None for indivisible oversized input.

    The first part alone may propose new relations. All parts retain source
    spans, inventory links and a compact identity index of the whole draft.
    Alternatives with the same variant_id are kept together.
    """
    prefix, data = text.rsplit("\n", 1)
    payload = json.loads(data)
    draft = payload.get("draft", [])
    if not draft or len({d["id"] for d in draft}) != len(draft):
        return None
    by_group: dict[tuple[str, str | int], list[Record]] = {}
    for d in draft:
        label = ("variant", d["variant_id"]) if d.get("variant_id") else ("id", d["id"])
        by_group.setdefault(label, []).append(d)
    units = list(by_group.values())
    identity = [
        {
            k: d[k]
            for k in ("id", "span", "work_id", "resource_id", "work", "name", "type", "variant_id")
            if k in d
        }
        for d in draft
    ]

    def render(part: list[Record], first: bool) -> tuple[str, Record]:
        obj = copy.deepcopy(payload)
        obj["draft"] = part
        local_ids = {d["id"] for d in part}
        obj["other_draft_identities"] = [d for d in identity if d["id"] not in local_ids]
        for k in ("attribute_candidates", "condition_candidates"):
            if k in obj:
                obj[k] = [d for d in obj[k] if d.get("id") in local_ids or d.get("id") is None]
        if not first:
            obj["unlinked_ids"] = []
            obj.pop("quarantined_candidates", None)
        instruction = (
            (
                "Проверь только полные записи draft. ID глобальные; "
                "другие связи из other_draft_identities не редактируй. "
            )
            + (
                "Предлагай add только для ещё отсутствующих отношений, учитывая полный список ID. "
                if first
                else "В этой части add должен быть пустым; новые связи проверяются в первой части. "
            )
            + "Сохрани единое значение variant_id и не меняй ID. Только JSON."
        )
        return prefix + "\n" + instruction + "\n" + dump(obj), obj

    groups: list[tuple[str, Record]] = []
    part: list[Record] = []
    for unit in units:
        trial = part + unit
        candidate, _ = render(trial, not groups)
        if part and (len(trial) > 8 or len(candidate.encode("utf-8")) > max_bytes - MARGIN):
            groups.append(render(part, not groups))
            part = unit[:]
        else:
            part = trial
    if part:
        groups.append(render(part, not groups))
    if len(groups) < 2 or any(
        len(prompt.encode("utf-8")) > max_bytes - MARGIN for prompt, _ in groups
    ):
        return None
    if {d["id"] for _, obj in groups for d in obj["draft"]} != {d["id"] for d in draft}:
        raise ValueError("Review split lost draft IDs")
    return groups


def install(v: RuntimeNamespace, runner: RuntimeNamespace, p: RuntimeNamespace) -> None:
    original: Callable[..., Record | None] = runner.bounded_request

    def bounded(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        if not phase.startswith("review_rows_") or len(text.encode("utf-8")) <= runner.MAX_BYTES:
            return original(db, method, row, phase, model, send, text)
        try:
            groups = partition(text, runner.MAX_BYTES)
        except (ValueError, TypeError, KeyError):
            groups = None
        if not groups:
            # Preserve the old explicit oversize/deferred status.
            return original(db, method, row, phase, model, send, text)
        runner.queue(db, method, row["fragment_id"], phase, "pending", f"split:{len(groups)}")
        print(f"  {phase}: oversized Review split into {len(groups)} requests", flush=True)
        combined: dict[str, list[Record]] = {k: [] for k in KEYS}
        for i, (prompt, obj) in enumerate(groups):
            # Include the prompt digest so every cached subrequest is bound to
            # its own content; never overwrite another stage's response.
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
            subphase = f"{phase}_v193_part_{i + 1}_{digest}"
            reply = original(db, method, row, subphase, model, send, prompt)
            if reply is None:
                runner.queue(
                    db, method, row["fragment_id"], phase, "deferred", f"part {i + 1} failed"
                )
                return None

            def scoped(response: Record, obj: Record = obj, i: int = i) -> Record:
                if response.get("finish_reason") != "stop":
                    raise ValueError("unfinished Review part")
                valid: dict[str, list[Record]]
                valid, rejected = p.scoped_edits(
                    response, set(map(int, obj["spans"])), {d["id"] for d in obj["draft"]}
                )
                if rejected or (i and valid["add"]):
                    raise ValueError("out-of-part Review edit")
                return valid

            try:
                valid = scoped(reply)
            except (ValueError, TypeError, KeyError, RecursionError):
                # Successful-but-out-of-scope responses are cached as received;
                # use one separate retry rather than getting stuck on that cache.
                head, payload = prompt.rsplit("\n", 1)
                retry = (
                    head
                    + "\nИсправь только указанные draft id. Не редактируй чужие записи. "
                    + ("add: []. " if i else "")
                    + "\n"
                    + payload
                )
                if len(retry.encode("utf-8")) > runner.MAX_BYTES:
                    return None
                second = original(db, method, row, subphase + "_scope_retry", model, send, retry)
                try:
                    if second is None:
                        raise ValueError("scope retry failed")
                    valid = scoped(second)
                except (ValueError, TypeError, KeyError, RecursionError):
                    runner.queue(
                        db, method, row["fragment_id"], phase, "deferred", f"part {i + 1} invalid"
                    )
                    return None
            for k in KEYS:
                combined[k].extend(valid[k])
        runner.queue(db, method, row["fragment_id"], phase, "received", f"merged:{len(groups)}")
        return {"raw": dump(combined), "finish_reason": "stop", "phase": phase}

    runner.bounded_request = bounded
