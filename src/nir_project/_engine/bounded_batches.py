"""Bounded batch extraction with shared transport and journal."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.baseline.gateway import Sender
from nir_project.data_io import Record

spec = importlib.util.spec_from_file_location("nir_v15", Path(__file__).with_name("transport.py"))
assert spec and spec.loader
_transport_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_transport_module)
p: RuntimeNamespace = _transport_module
v: RuntimeNamespace = p.v
ROOT = Path("results/dev120/runs")
# Conservative byte budget for tokenizer-independent limiting, not measured tokens.
MAX_BYTES = 16000
ROWS = 2
MAX_DRAFT = 8
MAX_ENTITIES = 20
BASE = (
    "Извлекай только подтверждённые связи работа–ресурс. span/cells — источник; "
    "main_work — родитель, не новая операция. Имя работы: действие+объект, без "
    "способа/места/инструмента; самостоятельную операцию не обобщай. Ресурс: полное "
    "название, существенная разновидность, mention дословно. labor=исполнитель, "
    "equipment=средство (включая используемую тару), material=расходуемый материал, "
    "norm=норма. Груз, адресат, результат работы и предмет демонтажа сами по себе не "
    "ресурсы. К-1 — роль, не разряд. Частичные строки не дополняй; «То же» наследует "
    "только подтверждённую операцию/оснастку, не груз и числа. Условия и альтернативы "
    "сохрани. Числа только из своей строки и столбца. Пустые заголовки/запреты не "
    "извлекай. Только JSON."
)
INSTRUCTIONS = {
    "inventory": (
        "Перечисли работы и ресурсы с id W1/R1, span, name, mention; ресурс также type. "
        "Добавь явные links с work_id/resource_id в той же строке. Не перебирай все пары. "
        'Не теряй несвязанные сущности. Ответ {"works":[],"resources":[],"links":[]}.'
    ),
    "primary": (
        "Проверь links, несвязанные сущности и каждый span. Используй глобальные "
        "work_id/resource_id; для нового объекта work/name/type/mention. Отдельно сохраняй "
        "grade,count,quantity,unit,per_quantity,per_unit,work_quantity,work_unit,"
        "attributes,conditions,variant_id; "
        "числа из соответствующих ячеек, не домысливай. Несколько норм — отдельно. Ответ "
        '{"items":[{"span":1,"work_id":"W1","resource_id":"R1"}]}.'
    ),
    "review": (
        "Проверь draft и unlinked_ids; добавь только подтверждённое. ID глобальные. update "
        "чисел требует точную цитату. drop только доказанный дубль или запрет с цитатой. "
        "Иначе flag с id,reason,evidence. Не меняй идентичность связи. Ответ "
        '{"add":[],"update":[],"drop":[],"flag":[]}.'
    ),
}


def dump(x: object) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def scoped_inventory(inv: Record, ids: set[int]) -> Record:
    works = [x for x in inv.get("works", []) if x.get("span") in ids]
    resources = [x for x in inv.get("resources", []) if x.get("span") in ids]
    w, r = {x["id"] for x in works}, {x["id"] for x in resources}
    return dict(
        works=works,
        resources=resources,
        links=[x for x in inv.get("links", []) if x["work_id"] in w and x["resource_id"] in r],
    )


def local_payload(payload: Record, group: list[str]) -> Record:
    ids = set(map(int, group))
    local = {
        k: val
        for k, val in payload.items()
        if k not in ("spans", "inventory", "draft", "unlinked_ids", "resource_role_candidates")
    }
    local["spans"] = {k: payload["spans"][k] for k in group}
    if "inventory" in payload:
        local["inventory"] = scoped_inventory(payload["inventory"], ids)
        if getattr(v, "_v18_4_installed", False) and "draft" in payload:
            raw = payload["inventory"]
            local_ids = {e["id"] for f in ("works", "resources") for e in local["inventory"][f]}
            aliases = local_ids | {
                str(a)
                for f in ("works", "resources")
                for e in local["inventory"][f]
                for a in e.get("source_ids", [])
            }
            candidates: list[Record] = []
            for record in raw.get("quarantined_candidates", []):
                x = record.get("candidate")
                if not isinstance(x, dict):
                    continue
                if x.get("span") not in ids and not (
                    str(x.get("work_id")) in aliases or str(x.get("resource_id")) in aliases
                ):
                    continue
                compact = {
                    "family": record.get("family"),
                    "candidate": {
                        k: x[k]
                        for k in ("id", "span", "name", "type", "mention", "work_id", "resource_id")
                        if k in x
                    },
                    "reason": record.get("reason"),
                }
                if len(dump(candidates + [compact]).encode()) > 900:
                    break
                candidates.append(compact)
            if candidates:
                local["quarantined_candidates"] = candidates
    if "draft" in payload:
        local["draft"] = [dict(x) for x in payload["draft"] if x["span"] in ids]
        # The same named entity is already described in Inventory. Keep draft attributes/IDs.
        inv = local["inventory"]
        for x in local["draft"]:
            for field, ident, family in (
                ("work", "work_id", "works"),
                ("name", "resource_id", "resources"),
            ):
                if any(e["id"] == x.get(ident) and e["name"] == x.get(field) for e in inv[family]):
                    x.pop(field, None)
        w = {e["id"] for e in inv["works"]}
        r = {e["id"] for e in inv["resources"]}
        local["unlinked_ids"] = [
            x
            for x in payload.get("unlinked_ids", [])
            if x.get("id") in w | r or (x.get("work_id") in w and x.get("resource_id") in r)
        ]
    if "resource_role_candidates" in payload:
        local["resource_role_candidates"] = [
            x for x in payload["resource_role_candidates"] if x["span"] in ids
        ]
    return local


def prompt_batches(
    row: Record,
    method: str,
    phase: str,
    draft: list[Record] | None = None,
    inventory: Record | None = None,
) -> list[tuple[Any, ...]]:
    # Only reuse v14's input builder, not its duplicated instruction prefix.
    source = v.prompt(row, method, phase == "review", draft, phase, inventory)
    payload = json.loads(source.rsplit("\n", 1)[1])
    chunks = {str(x["span"]): x for x in v.segments(row)}
    keys = list(payload["spans"])
    if not keys:
        return []
    table = any(isinstance(payload["spans"][k], dict) for k in keys)

    def render(group: list[str]) -> tuple[str, Record]:
        local = local_payload(payload, group)
        subset = [chunks[k] for k in group]
        if phase == "review" and getattr(v, "_v18_4_installed", False):
            from nir_project._engine.context_graph import scoped_chunk, typed_conditions

            evidence: list[Record] = []
            scope = {int(k): c for k, c in chunks.items()}
            inv = inventory or {}
            for d in payload.get("draft", []):
                if str(d.get("span")) not in group:
                    continue
                try:
                    x = v.assign_ids(d, inv)
                    if not all(x.get(k) for k in ("work", "name", "type")):
                        continue
                    c = scoped_chunk(row, x, scope[x["span"]], scope, inv)
                    for candidate in typed_conditions(x, c):
                        quote = next(
                            (
                                q
                                for q in [c["quote"]] + c.get("condition_context", [])
                                if candidate in q
                            ),
                            None,
                        )
                        if quote:
                            record = {"id": d.get("id"), "condition": candidate, "evidence": quote}
                            if len(dump(evidence + [record]).encode()) <= 900:
                                evidence.append(record)
                except (ValueError, TypeError, KeyError):
                    continue
            if evidence:
                local["condition_candidates"] = evidence
        if phase in ("primary", "review") and getattr(v, "_v18_5_installed", False):
            from nir_project._engine.graph_quality import attribute_hints

            candidates = attribute_hints(v, row, group, local, inventory, chunks, phase)
            if candidates:
                local["attribute_candidates"] = candidates
        scoped_row = dict(row, text=" ".join(s["quote"] for s in subset))
        hints = v.hints(method, scoped_row)
        if "general" in hints:
            hints["general"] = {
                "aliases": {
                    k: val
                    for k, val in v.read_config(v.GENERAL)["aliases"].items()
                    if k in scoped_row["text"].casefold()
                },
                "rules": v.read_config(v.GENERAL)["rules"],
            }
        examples = v.select_examples(subset, phase)[:1]
        core = BASE + "\n" + INSTRUCTIONS[phase]
        tail = "\n" + dump(local)
        if len((core + tail).encode()) > MAX_BYTES and getattr(v, "_v18_4_installed", False):
            for k in ("attribute_candidates", "condition_candidates", "quarantined_candidates"):
                local.pop(k, None)
                tail = "\n" + dump(local)
                if len((core + tail).encode()) <= MAX_BYTES:
                    break
        # Optional hints/examples may be omitted only if necessary to fit.
        for optional in (
            "\nПодсказки: " + dump(hints) + "\nПример: " + dump(examples),
            "\nПодсказки: " + dump(hints),
            "",
        ):
            text = core + optional + tail
            if len(text.encode("utf-8")) <= MAX_BYTES:
                return text, local
        return core + tail, local

    groups = []
    current: list[str] = []
    for k in keys:
        candidate = current + [k]
        text, local = render(candidate)
        inv = local.get("inventory", {})
        if current and (
            (table and len(candidate) > ROWS)
            or len(local.get("draft", [])) > MAX_DRAFT
            or len(inv.get("works", [])) + len(inv.get("resources", [])) > MAX_ENTITIES
            or len(text.encode("utf-8")) > MAX_BYTES
        ):
            groups.append(current)
            current = [k]
        else:
            current = candidate
    if current:
        groups.append(current)
    return [(phase + "_rows_" + "_".join(group), *render(group)) for group in groups]


def queue(
    db: sqlite3.Connection,
    method: str,
    fid: str,
    phase: str,
    status: str,
    detail: str | None = None,
) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS deferred_requests (
       method TEXT, fid TEXT, phase TEXT, status TEXT, detail TEXT,
       PRIMARY KEY(method,fid,phase))""")
    with db:
        db.execute(
            """INSERT INTO deferred_requests VALUES(?,?,?,?,?)
        ON CONFLICT(method,fid,phase) DO UPDATE SET
            status=excluded.status,detail=excluded.detail""",
            (method, fid, phase, status, detail),
        )


def bounded_request(
    db: sqlite3.Connection,
    method: str,
    row: Record,
    phase: str,
    model: str,
    send: Sender,
    text: str,
) -> Record | None:
    fid = row["fragment_id"]
    queue(db, method, fid, phase, "pending")
    if len(text.encode("utf-8")) > MAX_BYTES:
        queue(db, method, fid, phase, "oversize", str(len(text.encode("utf-8"))))
        return None
    try:
        result: Record | None = p.fetch_request(db, method, row, phase, model, send, text)
    except (v.PausedError, v.WindowClosedError) as exc:
        queue(db, method, fid, phase, "deferred", str(exc))
        raise
    # Journal byte count alongside the original v15 prompt/token/timing metadata.
    for seq, raw in db.execute(
        "SELECT seq,data FROM attempts WHERE method=? AND fid=? AND phase=?", (method, fid, phase)
    ):
        record = json.loads(raw)
        if "prompt_utf8_bytes" not in record:
            record["prompt_utf8_bytes"] = len(text.encode("utf-8"))
            with db:
                db.execute("UPDATE attempts SET data=? WHERE seq=?", (dump(record), seq))
    queue(
        db,
        method,
        fid,
        phase,
        "received" if result is not None else "deferred",
        None if result is not None else "transport_error",
    )
    return result


def inventory_scoped(
    answer: Record, ids: set[int], prefix: str
) -> tuple[dict[str, list[Record]], list[str]]:
    """Namespace local model IDs before global inventory validation."""
    out: dict[str, list[Record]] = {"works": [], "resources": [], "links": []}
    maps = {}
    rejected = []
    for kind in ("works", "resources"):
        if not isinstance(answer.get(kind), list):
            raise ValueError("missing inventory array " + kind)
        seen: set[str] = set()
        for x in answer[kind]:
            if not isinstance(x, dict) or type(x.get("span")) is not int or x["span"] not in ids:
                rejected.append("outside_inventory_batch")
                continue
            old = str(x.get("id", ("W" if kind == "works" else "R") + str(len(seen) + 1)))
            if old in seen:
                rejected.append("duplicate_inventory_id")
                continue
            seen.add(old)
            maps[kind, old] = prefix + ":" + old
            out[kind].append(dict(x, id=maps[kind, old]))
    if not isinstance(answer.get("links"), list):
        raise ValueError("missing inventory links")
    for x in answer["links"]:
        try:
            out["links"].append(
                dict(
                    work_id=maps["works", str(x["work_id"])],
                    resource_id=maps["resources", str(x["resource_id"])],
                )
            )
        except (KeyError, TypeError):
            rejected.append("outside_inventory_link")
    return out, rejected


STATE: dict[tuple[str, str], Record] = {}


def fetch(
    db: sqlite3.Connection,
    method: str,
    row: Record,
    phase: str,
    model: str,
    send: Sender,
    draft: list[Record] | None = None,
    inventory: Record | None = None,
) -> Record | None:
    key = method, row["fragment_id"]
    info = STATE.setdefault(key, {})
    if phase == "review" and not info.get("primary", {}).get("complete", True):
        # Do not create unstable review requests from an incomplete Primary.
        info[phase] = dict(
            complete=False, quality_ok=False, batches=[], pause=info["primary"].get("pause")
        )
        return dict(
            raw=dump(dict(add=[], update=[], drop=[], flag=[])), finish_reason="stop", phase=phase
        )
    group = prompt_batches(row, method, phase, draft, inventory)
    keys = {
        "inventory": ("works", "resources", "links"),
        "primary": ("items",),
        "review": ("add", "update", "drop", "flag"),
    }[phase]
    combined: dict[str, list[Record]] = {k: [] for k in keys}
    outcomes = []
    pause = None
    for i, (name, text, local) in enumerate(group):
        ids = set(map(int, local["spans"]))
        try:
            reply = bounded_request(db, method, row, name, model, send, text)
        except (v.PausedError, v.WindowClosedError) as exc:
            pause = str(exc)
            # Save unattempted work in the explicit deferred queue.
            for later, _, _ in group[i + 1 :]:
                queue(db, method, row["fragment_id"], later, "pending", "not reached")
            outcomes.append(dict(phase=name, status="deferred"))
            break
        if reply is None:
            outcomes.append(dict(phase=name, status="deferred"))
            continue
        rejected = []
        try:
            if phase == "review":
                valid, rejected = p.scoped_edits(reply, ids, {x["id"] for x in local["draft"]})
            elif phase == "inventory":
                valid, rejected = inventory_scoped(v.json_answer(reply), ids, name)
            else:
                answer = v.json_answer(reply)
                if not isinstance(answer.get("items"), list):
                    raise ValueError("missing primary items")
                valid = {"items": []}
                inv_ids = {x["id"] for k in ("works", "resources") for x in local["inventory"][k]}
                for x in answer["items"]:
                    if (
                        not isinstance(x, dict)
                        or type(x.get("span")) is not int
                        or x["span"] not in ids
                        or any(x.get(k) and x[k] not in inv_ids for k in ("work_id", "resource_id"))
                    ):
                        rejected.append("outside_primary_batch")
                    else:
                        valid["items"].append(x)
            for k in keys:
                # Distinct alternative IDs from different local batches must not
                # accidentally merge into a single Strict alternative group.
                if phase == "primary" and k == "items":
                    for x in valid[k]:
                        if isinstance(x.get("variant_id"), str):
                            x["variant_id"] = name + ":" + x["variant_id"]
                if phase == "review" and k == "add":
                    existing = {d.get("variant_id") for d in local["draft"]}
                    for x in valid[k]:
                        if isinstance(x.get("variant_id"), str) and x["variant_id"] not in existing:
                            x["variant_id"] = name + ":" + x["variant_id"]
                combined[k].extend(valid[k])
            outcomes.append(
                dict(
                    phase=name,
                    status="scope_error" if rejected else "ok",
                    rejected=rejected,
                    **(
                        {"quarantined_response": v.json_answer(reply)}
                        if rejected
                        and phase == "inventory"
                        and getattr(v, "_v18_3_installed", False)
                        else {}
                    ),
                )
            )
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            outcomes.append(dict(phase=name, status="invalid_response", reason=str(exc)[:180]))
    complete = len(outcomes) == len(group) and all(x["status"] != "deferred" for x in outcomes)
    info[phase] = dict(
        complete=complete,
        quality_ok=complete and all(x["status"] == "ok" for x in outcomes),
        batches=outcomes,
        pause=pause,
        expected=len(group),
    )
    reply = dict(raw=dump(combined), finish_reason="stop", phase=phase)
    info[phase]["merged_reply"] = reply
    if phase == "inventory" and not complete:
        if pause:
            raise v.PausedError(pause)
        return None  # Never invent stable IDs from a changing set of inventory groups.
    return reply


def run_one(
    db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
) -> Record | None:
    k = method, row["fragment_id"]
    STATE.pop(k, None)
    try:
        result: Record | None = p.original_run_one(db, method, row, model, send)
        if result is None:
            return None
        if method == "B3":
            result["execution_status"] = "completed"
            return result
        info = STATE[k]
        result["stage_batches"] = {
            s: {a: b for a, b in x.items() if a != "merged_reply"} for s, x in info.items()
        }
        complete = all(info.get(s, {}).get("complete") for s in INSTRUCTIONS)
        result["execution_status"] = "completed" if complete else "partial"
        result["review_pause"] = next((x["pause"] for x in info.values() if x.get("pause")), None)
        result["review_status"] = result["review_status"] if complete else "incomplete"
        if not complete or not all(x["quality_ok"] for x in info.values()):
            result["status"] = "partial" if result["relations"] else "invalid_response"
        source = v.method_input(row)
        raw_inventory = v.checked_inventory(info["inventory"]["merged_reply"], source)
        first = v.parse(
            source, info["primary"]["merged_reply"], method, inventory=result["inventory"]
        )
        recovered, _ = v.recover_links(source, method, result["inventory"], first)
        # Preserve project work volume independently of the unit-of-norm basis.
        from nir_project.core.grounding import nums
        from nir_project.core.table_roles import row_uid

        table_by_id = {
            row_uid(source, c): c for c in v.segments(source) if isinstance(c["content"], dict)
        }
        for rel in result["relations"]:
            chunk = table_by_id.get(rel.get("table_row_uid"))
            if chunk and chunk["kind"] in ("labor_norm", "work_volume"):
                cells = chunk["content"]["cells"]
                if "work_quantity" in cells and "work_quantity" not in chunk["content"].get(
                    "incomplete_columns", []
                ):
                    vals = nums(str(cells["work_quantity"]))
                    if len(vals) == 1:
                        rel["work"]["source_work_volume"] = {
                            "value": vals[0],
                            "unit_basis": cells.get("unit"),
                            "column": "work_quantity",
                        }
        result["primary_attribute_audit"] = first.get("attribute_audit", [])
        result["stage_predictions"] = dict(
            inventory=raw_inventory,
            primary=first["relations"],
            before_attribute_validation=first.get("before_attribute_validation", []),
            recovery=recovered["relations"],
            review=result["relations"],
        )
        return result
    finally:
        STATE.pop(k, None)


def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
    m: Record = p.manifest(args, rows)
    m["protocol"] = "extraction-v16"
    for path in (Path(__file__), Path(__file__).with_name("stage_diagnostics.py")):
        m["hashes"][path.resolve().relative_to(Path.cwd()).as_posix()] = v.sha(path)
    m["batch_limits"] = dict(
        max_prompt_utf8_bytes=MAX_BYTES,
        max_rows=ROWS,
        target_draft=MAX_DRAFT,
        target_entities=MAX_ENTITIES,
        max_output_tokens=4096,
    )
    return m


def configure() -> None:
    from nir_project._engine.stage_diagnostics import install

    p.configure()
    p.ROOT = v.ROOT = ROOT
    v.manifest = manifest
    v.fetch = fetch
    p.run_one = run_one
    # Preserve partial predictions while continuing other methods.
    install(v, p)
