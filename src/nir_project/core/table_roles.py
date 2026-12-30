"""Conservative source-only row and caption enrichment. No gold labels."""

import hashlib
import re
from typing import Any

from nir_project.core.grounding import match_words, nums
from nir_project.core.pdf_layout import segments as segments

Record = dict[str, Any]


def row_uid(row: Record, seg: Record) -> str:
    loc = row.get("text_locator") or {}
    from nir_project.core.pdf_layout import snapshot

    absolute = loc.get("start", 0) + seg.get("start", 0)
    end = loc.get("start", 0) + seg.get("end", 0)
    snap = snapshot()["pages"].get(f"{loc.get('doc_id')}:{loc.get('page')}", {})
    candidates = [
        r
        for r in snap.get("rows", [])
        if r["kind"] == seg["kind"] and r["start"] <= absolute < r["end"] and end <= r["end"]
    ]
    if len(candidates) == 1:
        r = candidates[0]
        anchor = str((r["table_id"], r["start"], r["end"]))
    else:
        anchor = str((absolute, end, seg.get("quote", "")))
    value = "|".join(
        map(str, (loc.get("doc_id", row.get("fragment_id")), loc.get("page"), seg["kind"], anchor))
    )
    return "ROW-" + hashlib.sha256(value.encode()).hexdigest()[:20]


def enrich_inventory(row: Record, inv: Record) -> Record:
    out = {
        **inv,
        "works": [dict(x) for x in inv["works"]],
        "resources": [dict(x) for x in inv["resources"]],
        "links": list(inv["links"]),
    }

    def entity(key: str, n: int, name: str, kind: str = "", **fields: Any) -> Record:
        goods = out[key]
        found = next(
            (
                x
                for x in goods
                if x["span"] == n
                and (not kind or x.get("type") == kind)
                and match_words(name, x["name"])
                and match_words(x["name"], name)
            ),
            None,
        )
        if found is None:
            prefix = "TW" if key == "works" else "TR"
            ident = f"{prefix}{n}_v14_{len(goods) + 1}"
            found = dict(id=ident, span=n, name=name, origin="source_rule", **fields)
            if kind:
                found["type"] = kind
            goods.append(found)
        return found

    def link(w: Record, r: Record) -> None:
        e = dict(work_id=w["id"], resource_id=r["id"])
        if e not in out["links"]:
            out["links"].append(e)

    for seg in segments(row):
        n = seg["span"]
        content = seg["content"]
        if seg["kind"] == "prose":
            m = re.search(r"\bинструменты\s+для\s+([^;:.]+?)\s+[аa]\s*[-–]", seg["quote"], re.I)
            if m:
                title = m[1].strip()
                title = re.sub(r"^кирпичной кладки$", "кирпичная кладка", title, flags=re.I)
                w = entity("works", n, title)
                # The caption itself establishes the relation; list markers delimit items.
                items = re.split(r"(?:^|;|\s)\s*[а-дa-e]\s*[-–]\s*", seg["quote"][m.end() - 2 :])
                for item in items:
                    item = re.split(r"\bРис\.", item, flags=re.I)[0].strip(" ;.-")
                    if not item or not re.search(r"[а-яё]{3}", item, re.I):
                        continue
                    item = re.sub(r"^(расшивка) для .+$", r"\1", item, flags=re.I)
                    r = entity("resources", n, item, "equipment")
                    link(w, r)
            continue
        if not isinstance(content, dict) or seg["kind"] == "non_assertion":
            continue
        uid = row_uid(row, seg)
        for e in out["works"] + out["resources"]:
            if e["span"] == n:
                e["row_uid"] = uid
        if seg["kind"] != "labor_norm":
            continue
        c = content["cells"]
        operation = str(c.get("operation", "")).strip()
        if not operation:
            continue
        prior = (seg.get("prior_operation") or {}).get("text", "")
        inherited = bool(re.match(r"^то же\b", operation, re.I))
        if inherited:
            # Only known transport pattern; no previous cargo/number copied.
            if not re.search(r"\bподача\b", prior, re.I):
                continue
            local = re.sub(r"^то же\s*", "", operation, flags=re.I).strip()
            cargo = re.split(r"\s+(?:до|по|при|на поддон)\b", local, maxsplit=1, flags=re.I)[
                0
            ].strip()
            if not cargo or not re.search(r"[а-яё]{3}", cargo, re.I):
                continue
            work_name = "подача " + cargo
        else:
            work_name = operation
            if re.match(r"^подача поддонов с ", operation, re.I):
                work_name = re.sub(r"^подача поддонов с ", "подача ", operation, flags=re.I)
                work_name = re.split(r"\s+при массе", work_name, maxsplit=1, flags=re.I)[0]
        selected_work = next(
            (
                x
                for x in out["works"]
                if x["span"] == n and x["name"] == operation and not inherited
            ),
            None,
        )
        w = (
            selected_work
            if selected_work is not None
            else entity("works", n, work_name, row_uid=uid)
        )
        w["row_uid"] = uid
        source = operation + (" " + prior if inherited else "")
        candidates = []
        if re.search(r"башенн\w*\s+кран", source, re.I):
            candidates.append(("equipment", "башенный кран"))
        if re.search(r"\bподача\b", source, re.I) and re.search(r"\bподдон", source, re.I):
            candidates.append(("equipment", "поддон"))
        if not inherited:
            if re.search(
                r"\b(?:укладка|монтаж)\b.*сборных железобетонных перемычек", operation, re.I
            ):
                candidates.append(("material", "сборные железобетонные перемычки"))
            if re.search(r"\bукладка\b.*арматурных стержней", operation, re.I):
                candidates.append(("material", "арматурные стержни"))
        for typ, name in candidates:
            r = entity("resources", n, name, typ, row_uid=uid)
            r["row_uid"] = uid
            link(w, r)
        for r in out["resources"]:
            if (
                r["span"] == n
                and r["type"] == "norm"
                and c.get("labor_cost_person_hour")
                and nums(c["labor_cost_person_hour"])
            ):
                link(w, r)
    return out
