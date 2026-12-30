"""Evidence-scoped repair of inventory and references."""

from __future__ import annotations

import copy
import re
import sqlite3
from collections.abc import Callable

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.baseline.gateway import Sender
from nir_project.core.grounding import match_words
from nir_project.data_io import Record


def merge_repair(
    original: Record, proposed: Record, validate: Callable[[Record], Record]
) -> Record | None:
    """Keep accepted old entities; replace rejected candidates only with validated
    entities bearing the original ID. New IDs are namespaced by the caller group."""
    result = copy.deepcopy(original)
    old = validate(original)
    new = validate(proposed)
    maps: dict[str, dict[str, str]] = {}
    for family, prefix in (("works", "W"), ("resources", "R")):
        if not isinstance(result.get(family), list):
            result[family] = []
        accepted = {x["id"] for x in old[family]}
        candidates = {x["id"] for x in new[family]}
        positions = {
            str(x.get("id", prefix + str(i + 1))): i
            for i, x in enumerate(result[family])
            if isinstance(x, dict)
        }
        maps[family] = {}
        for i, x in enumerate(proposed.get(family, []) or [], 1):
            if not isinstance(x, dict) or prefix + str(i) not in candidates:
                continue
            ident = str(x.get("id", prefix + str(i)))
            if ident in positions:
                j = positions[ident]
                if prefix + str(j + 1) not in accepted:
                    result[family][j] = dict(x, id=ident)
                    maps[family][ident] = ident
                elif all(result[family][j].get(k) == x.get(k) for k in ("span", "name", "type")):
                    maps[family][ident] = ident
            else:
                duplicate = next(
                    (
                        key
                        for key, j in positions.items()
                        if all(
                            result[family][j].get(k) == x.get(k) for k in ("span", "name", "type")
                        )
                        and prefix + str(j + 1) in accepted
                    ),
                    None,
                )
                if duplicate is not None:
                    maps[family][ident] = duplicate
                else:
                    positions[ident] = len(result[family])
                    result[family].append(dict(x, id=ident))
                    maps[family][ident] = ident
    links = result.get("links")
    if not isinstance(links, list):
        links = []
    result["links"] = links
    for edge in proposed.get("links", []) or []:
        if not isinstance(edge, dict):
            continue
        w = maps["works"].get(str(edge.get("work_id")))
        r = maps["resources"].get(str(edge.get("resource_id")))
        if w and r and dict(work_id=w, resource_id=r) not in links:
            links.append(dict(work_id=w, resource_id=r))
    return result


def alias_id(value: object, candidates: list[Record]) -> str | None:
    if not isinstance(value, str):
        return None
    matches = [e for e in candidates if value in e.get("source_ids", []) or value == e["id"]]
    return matches[0]["id"] if len(matches) == 1 else None


def explicit_continuation(work: Record, resource: Record, chunks: dict[int, Record]) -> bool:
    """A preceding prose heading introduces a list. No table cross-row guesses."""
    from nir_project._engine.graph_quality import numbered_reference

    if numbered_reference(work, resource, chunks):
        return True
    from nir_project._engine.context_graph import continuation

    if continuation(work, resource, chunks):
        return True
    a, b = chunks.get(work["span"]), chunks.get(resource["span"])
    if (
        not a
        or not b
        or a["kind"] != "prose"
        or b["kind"] != "prose"
        or work["span"] >= resource["span"]
    ):
        return False
    if not match_words(work["name"], a["quote"]) or not match_words(resource["name"], b["quote"]):
        return False
    if resource["span"] == work["span"] + 1 and re.search(
        "^\\s*(?:для (?:этой |данной )?работы|для этого|при этом|для выполнения (?:этой "
        "|данной )?операции)\\b",
        b["quote"],
        re.I,
    ):
        return bool(
            re.search(r"использу|применя|необходим|требу", b["quote"], re.I)
            and not re.search(r"не допуска|запрещ|не использу|не примен", b["quote"], re.I)
        )
    if not re.search(
        r"(?:следующ\w*|необходим\w*|применя\w*|использу\w*|включа\w*|инструмент\w*|материал\w*|оборудован\w*)[^:;]*:\s*$",
        a["quote"],
        re.I,
    ):
        return False
    return not any(
        chunks.get(i, {}).get("kind") != "prose"
        or not re.match(r"\s*(?:[-—–•]|\d+[.)])", chunks[i]["quote"])
        for i in range(work["span"] + 1, resource["span"] + 1)
    )


def install(v: RuntimeNamespace, runner: RuntimeNamespace) -> None:
    from nir_project._engine.strict_attributes import properties

    v.table_properties = properties
    old_checked: Callable[..., Record] = v.checked_inventory

    def checked(reply: Record, row: Record) -> Record:
        result = old_checked(reply, row)
        obj = v.json_answer(reply)
        # Stable original IDs can disambiguate model references after renumbering.
        for family, prefix in (("works", "W"), ("resources", "R")):
            for e in result[family]:
                m = re.fullmatch(prefix + r"(\d+)", e["id"])
                if not m:
                    continue
                original = obj[family][int(m[1]) - 1]
                ident = str(original.get("id", e["id"]))
                e["source_ids"] = [ident]
                if ":" in ident:
                    e["source_ids"].append(ident.rsplit(":", 1)[1])
        # Reintroduce a cross-span link only if the source explicitly introduces
        # an enumerated prose list and the resource occurs in that list.
        chunks = {c["span"]: c for c in v.segments(row)}
        maps = {}
        for f in ("works", "resources"):
            candidates: dict[str, list[Record]] = {}
            for e in result[f]:
                candidates.setdefault(e.get("source_ids", [e["id"]])[0], []).append(e)
            maps[f] = {k: es[0] for k, es in candidates.items() if len(es) == 1}
        restored = []
        for edge_index, edge in enumerate(obj.get("links", []) or [], 1):
            if not isinstance(edge, dict):
                continue
            w = maps["works"].get(str(edge.get("work_id")))
            r = maps["resources"].get(str(edge.get("resource_id")))
            if not w or not r or w["span"] == r["span"] or not explicit_continuation(w, r, chunks):
                continue
            if (
                len(
                    [
                        e
                        for e in result["works"]
                        if e["span"] == w["span"] and explicit_continuation(e, r, chunks)
                    ]
                )
                != 1
            ):
                continue
            # A scoped work alias preserves the origin; downstream parser still
            # requires grounding against the local span (or proven list context).
            shadow = dict(
                w,
                id="W_list_" + w["id"] + "_" + str(r["span"]),
                span=r["span"],
                source_span=w["span"],
            )
            shadow.pop("mention", None)
            if not any(e["id"] == shadow["id"] for e in result["works"]):
                result["works"].append(shadow)
            link = dict(work_id=shadow["id"], resource_id=r["id"])
            if link not in result["links"]:
                result["links"].append(link)
            restored.append(edge)
            result["rejected"] = [
                e
                for e in result["rejected"]
                if not (e.get("kind") == "link" and e.get("index") == edge_index)
            ]
        result["cross_span_recovered"] = restored
        return result

    v.checked_inventory = checked
    old_supported: Callable[..., bool] = v.entity_supported

    def supported(row: Record, entity: Record, kind: str, chunk: Record) -> bool:
        if old_supported(row, entity, kind, chunk):
            return True
        if kind != "work" or chunk["kind"] != "prose":
            return False
        chunks = {c["span"]: c for c in v.segments(row)}
        # Explicit introduction plus enumerated resource. Check using literal
        # local text, not arbitrary neighbouring operation or document title.
        for i, _c in chunks.items():
            if i >= chunk["span"]:
                continue
            w = {"name": entity["name"], "span": i}
            if explicit_continuation(w, {"name": chunk["quote"], "span": chunk["span"]}, chunks):
                return True
        return False

    v.entity_supported = supported
    old_assign: Callable[..., Record] = v.assign_ids

    def assign(item: Record, inventory: Record) -> Record:
        from nir_project._engine.work_hierarchy import repair_references

        x = repair_references(item, inventory)
        return old_assign(x, inventory)

    v.assign_ids = assign
    old_add: Callable[..., Record] = v.add_table_inventory

    def add(row: Record, inventory: Record) -> Record:
        result = old_add(row, inventory)
        chunks = {c["span"]: c for c in v.segments(row)}
        main = v.main_context(row)
        # A confirmed heading supplies the omitted subject of a technique.
        # Do not attach control, transport, prohibition or independent operations.
        positive = re.compile(
            r"разравнив|расстил|подгреб|осаж|зажима|укладыва|вынима|прижима|наноси", re.I
        )
        bad = re.compile(r"запрещ|не допуска|контрол|провер|перегруз|подача|доставк|демонтаж", re.I)
        for r in result.get("resources", []):
            c = chunks.get(r["span"])
            if not c or c["kind"] != "prose":
                continue
            q = c["quote"]
            local = [w for w in result["works"] if w["span"] == r["span"]]
            if local or not main or not positive.search(q) or bad.search(q):
                continue
            if r["type"] not in ("material", "equipment") or not match_words(r["name"], q):
                continue
            if not v.entity_supported(row, {"name": main}, "work", c):
                continue
            w = {
                "id": "W_heading_" + str(r["span"]),
                "span": r["span"],
                "name": main,
                "origin": "explicit_heading",
            }
            result["works"].append(w)
            # Link only if a direct use predicate is present around the mention.
            for other in result["resources"]:
                if (
                    other["span"] == r["span"]
                    and other["type"] in ("equipment", "material")
                    and match_words(other["name"], q)
                    and not v.excluded_role(main, other["name"], other["type"], q)
                ):
                    edge = {"work_id": w["id"], "resource_id": other["id"]}
                    if edge not in result["links"]:
                        result["links"].append(edge)
        for r in result.get("resources", []):
            matches = [w for w in result["works"] if explicit_continuation(w, r, chunks)]
            if len(matches) != 1:
                continue
            w = matches[0]
            head = chunks[w["span"]]["quote"]
            expected = {
                "material": r"материал",
                "equipment": r"инструмент|оборудован|приспособлен",
                "labor": r"исполнител|рабочи|бригада",
            }.get(r["type"])
            if not expected or not (
                re.search(expected, head, re.I)
                or re.search(
                    "^\\s*(?:для (?:этой |данной |указанной )?работы|для этого|при "
                    "этом|для (?:этой |данной |указанной )?операции)|\\b(?:для|при "
                    "выполнении)\\s+(?:операции|работы)\\s*(?:№\\s*)?\\d+",
                    chunks[r["span"]]["quote"],
                    re.I,
                )
            ):
                continue
            local = [e for e in result["works"] if e["span"] == r["span"]]
            if any(e.get("source_span") != w["span"] for e in local):
                continue
            shadow = dict(
                w,
                id="W_list_" + w["id"] + "_" + str(r["span"]),
                span=r["span"],
                source_span=w["span"],
            )
            shadow.pop("mention", None)
            if not any(e["id"] == shadow["id"] for e in result["works"]):
                result["works"].append(shadow)
            edge = dict(work_id=shadow["id"], resource_id=r["id"])
            if edge not in result["links"]:
                result["links"].append(edge)
        return result

    v.add_table_inventory = add
    old_req: Callable[..., Record | None] = runner.bounded_request

    def request(
        db: sqlite3.Connection,
        method: str,
        row: Record,
        phase: str,
        model: str,
        send: Sender,
        text: str,
    ) -> Record | None:
        response = old_req(db, method, row, phase, model, send, text)
        if response is None:
            return None
        if phase.startswith("primary_rows_"):
            try:
                payload = __import__("json").loads(text.rsplit("\n", 1)[1])
                obj = v.json_answer(response)
                from nir_project._engine.work_hierarchy import repair_references

                obj["items"] = [repair_references(x, payload["inventory"]) for x in obj["items"]]
                return dict(response, raw=__import__("json").dumps(obj, ensure_ascii=False))
            except (ValueError, KeyError, TypeError):
                return response
        if not phase.startswith("inventory_rows_") or phase.endswith("_repair"):
            return response
        import json

        try:
            try:
                obj = v.json_answer(response)
            except (ValueError, TypeError):
                obj = {}

            def validate(o: Record) -> Record:
                checked: Record = v.checked_inventory(
                    dict(raw=json.dumps(o, ensure_ascii=False), finish_reason="stop"), row
                )
                return checked

            checked = validate(obj)
            if not checked.get("rejected") and (checked["works"] or not checked["resources"]):
                return response
            prefix, tail = text.rsplit("\n", 1)
            local = json.loads(tail)
            # Send compact rejected candidates and original links only, never duplicate
            # accepted entity descriptions or copy the entire previous prompt.
            local["rejected_candidates"] = checked.get(
                "quarantined_candidates", checked["rejected"]
            )
            local["previous_ids"] = {
                f: [
                    {"id": e.get("id"), "span": e.get("span"), "name": e.get("name")}
                    for e in (obj.get(f) or [])
                    if isinstance(e, dict)
                ]
                for f in ("works", "resources")
            }
            prompt = (
                prefix + "\nИсправь отвергнутые сущности по spans. Сохрани исходные ID и links, не "
                "удаляй валидные. Верни works/resources/links.\n" + runner.dump(local)
            )
            if len(prompt.encode()) > runner.MAX_BYTES:
                return response
            repaired = old_req(db, method, row, phase + "_repair", model, send, prompt)
            if repaired is None:
                return response
            proposal = v.json_answer(repaired)
            spans = {int(n) for n in local["spans"]}
            if any(not isinstance(proposal.get(f), list) for f in ("works", "resources", "links")):
                return response
            if any(
                not isinstance(e, dict) or e.get("span") not in spans
                for f in ("works", "resources")
                for e in proposal[f]
            ):
                return response
            merged = merge_repair(obj, proposal, validate)
            return dict(response, raw=json.dumps(merged, ensure_ascii=False))
        except (ValueError, KeyError, TypeError):
            return response

    runner.bounded_request = request
