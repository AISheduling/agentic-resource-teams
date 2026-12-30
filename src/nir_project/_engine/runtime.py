"""Sequential DEV extraction. Atomic response cache, no implicit pilot or parallel calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import time
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime
from email.utils import parsedate_to_datetime
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nir_project._engine.contracts import GatewayTransport
from nir_project.baseline.gateway import (
    MODELS as MODELS,
)
from nir_project.baseline.gateway import (
    Gateway as Gateway,
)
from nir_project.baseline.gateway import (
    Sender,
    WindowClosedError,
    error_metadata,
    fingerprint,
)
from nir_project.baseline.local_nlp import extract
from nir_project.config import load_settings
from nir_project.core.canonical_naming import (
    excluded_role,
    resource_parts,
    role_hints,
    type_conflict,
    work_parts,
)
from nir_project.core.compact import parse as parse_compact
from nir_project.core.compact import resource_scores, summary
from nir_project.core.grounding import grounded, table_properties
from nir_project.core.normalization import load_dictionary, name_form, normalize_name
from nir_project.core.pdf_layout import SNAPSHOT, segments
from nir_project.core.response_json import decode_response, json_answer
from nir_project.core.schema import validate_fragment
from nir_project.data_io import Record, method_input, prediction_record, read_jsonl, write_jsonl
from nir_project.evaluation.metrics import score
from nir_project.evaluation.run_evaluation import diagnostics, evaluate
from nir_project.evaluation.semantic import semantic_scores

TERMS = Path("configs/terms.json")


@cache
def catalog() -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, str], Record]:
    data = json.loads(TERMS.read_text(encoding="utf-8"))

    def index(groups: dict[str, list[str]], kind: str | None = None) -> dict[str, str]:
        out: dict[str, str] = {}
        for label, aliases in groups.items():
            dest = normalize_name(label, kind)
            for alias in (label, *aliases):
                k = normalize_name(alias, kind)
                if out.setdefault(k, dest) != dest:
                    raise ValueError(f"Conflicting alias {alias}")
        return out

    return (
        index(data["works"]),
        {k: index(groups, k) for k, groups in data["resources"].items()},
        index(data["work_families"]),
        data,
    )


def work_name(s: str, context: str | None = None) -> str:
    works = catalog()[0]
    value = normalize_name(s)
    # Strip specification suffixes only on recognized masonry titles.
    base = re.split(r"\s+толщиной\s+\d+(?:[.,]\d+)?\s*(?:см|мм)\b", value)[0]
    if base.startswith("кладка ") and base in works:
        value = base
    if context and value in ("кладка внутренних стен", "кладка наружных стен"):
        title = work_name(context.splitlines()[0])
        if title == value.replace(" стен", " кирпичных стен"):
            value = title
    return works.get(value, value)


def resource_name(s: str, kind: str, source: str) -> str:
    value = normalize_name(s, kind)
    if kind == "labor":
        value = re.sub(r"^каменщик\s+[кk]\s*[-–]\s*\d+$", "каменщик", value)
    value = catalog()[1].get(kind, {}).get(value, value)
    if (
        kind == "material"
        and value == "раствор"
        and re.search(r"\bкладк\w*|\bкладочн\w*", source, re.I)
        and not re.search(r"цементн|известков|добавк|противомороз|гипсов|марка|марки", source, re.I)
    ):
        return "кладочный раствор"
    return value


def reason(text: str) -> None | str:
    """High precision rules for a standalone piece of evidence, not a document."""
    t = name_form(text)
    if re.fullmatch(r".+\.{3,}\s*\d+", t) and not re.search(r"[;!?]", t):
        return "contents"
    if re.fullmatch(r"(?:\d+(?:\.\d+)*\s+)?(?:оглавление|содержание)", t):
        return "contents"
    if re.fullmatch(
        r"(?:\d+(?:\.\d+)*\s+)?кладка (?:\w+ ){0,5}(?:стен|перегородок)"
        r"(?: толщиной \d+(?:[.,]\d+)? (?:см|мм)"
        r"(?: в \d+(?:[.,]\d+)? кирпича?)?"
        r"(?: под штукатурку)?(?: с армированием металлической сеткой)?)?",
        t,
    ):
        return "title"
    if re.match(r"^(?:\d+(?:\.\d+)*\.? )?(?:запрещается|запрещено|не допускается|нельзя)\b", t):
        if not re.search(
            r"[;.!?]\s|\b(?:но|однако|кроме|необходимо|следует|разрешается)\b|,\s",
            t,
        ):
            return "prohibition"
        # Lists of prohibited objects; a mixed instruction stays for review.
        if re.match(r"^запрещается сбрасывать\b", t) and not re.search(
            r"[;.!?]\s|\b(?:но|однако|кроме|необходимо|следует|разрешается|нужно|долж\w*|использ\w*|применя\w*)\b",
            t,
        ):
            return "prohibition"
    return None


def view(row: Record, pred: Record, family: bool = False) -> list[Record]:
    result = []
    context = row.get("context") or ""
    source = context + "\n" + row["text"]
    for rel in pred["relations"]:
        w = work_name(rel["work"]["name"], context)
        if family:
            w = catalog()[2].get(w, w)
        res = rel["resource"]
        n = resource_name(res["name"], res["type"], source)
        result.append({**rel, "work": {**rel["work"], "name": w}, "resource": {**res, "name": n}})
    return result


def extra_scores(gold: Record, pred: Record) -> dict[str, dict[str, int | float | None]]:
    output = {}
    for family, label in ((False, "canonical"), (True, "semantic_family")):
        ref = {f: view(r, r, family) for f, r in gold.items()}
        actual = {
            f: view(gold[f], r, family)
            for f, r in pred.items()
            if not r.get("error") and r.get("status") != "invalid_response"
        }
        output[label] = score(ref, actual)
        if not family:
            output["canonical_strict"] = score(ref, actual, strict=True)
    return output


def differences(gold: Record, pred: dict[str, Record]) -> Iterator[Record]:
    from collections import Counter

    from nir_project.evaluation.metrics import key

    for f, row in gold.items():
        p = pred[f]
        g = Counter(map(key, view(row, row)))
        got = Counter(map(key, view(row, p)))
        yield dict(
            fragment_id=f,
            expected=list(g.elements()),
            predicted=list(got.elements()),
            missed=list((g - got).elements()),
            extra=list((got - g).elements()),
            evidence_filter=p.get("filtered", []),
        )


def apply_rules(source: Record, parsed: Record) -> Record:
    removed = []
    kept = []
    for rel in parsed["relations"]:
        why = reason(rel["quote"]) or reason(source["text"])
        if why:
            removed.append(dict(reason=why, relation=rel))
        else:
            kept.append(rel)
    if removed:
        parsed = {
            **parsed,
            "relations": kept,
            "filtered": removed,
            "status": parsed["status"] if kept else "empty",
        }
    return parsed


PROMPT = Path("configs/prompts/extraction.txt")
PRIMARY = Path("configs/prompts/primary.txt")
REVIEW = Path("configs/prompts/review.txt")
INVENTORY = Path("configs/prompts/inventory.txt")
FEWSHOT = Path("configs/fewshot.json")
GENERAL = Path("configs/general.json")
PILOT = Path("configs/pilot.json")
BASIC_FIELDS = ("name", "type", "work", "span")
EXTRA = (
    "count",
    "grade",
    "quantity",
    "unit",
    "per_quantity",
    "per_unit",
    "work_quantity",
    "work_unit",
    "attributes",
    "conditions",
    "variant_id",
)
KINDS = ("labor", "material", "equipment", "norm")


@cache
def read_config(path: Path) -> Record:
    data: Record = json.loads(path.read_text(encoding="utf-8"))
    return data


def clean_pdf(text: str) -> str:
    return " ".join(re.sub(r"\xad\s*", "", text).split())


def spans(text: str) -> list[Record]:
    return [s["quote"] for s in segments({"text": text})]


def heading(context: str) -> str | None:
    if not context:
        return None
    h = clean_pdf(context.splitlines()[0]).lower().strip(" .")
    if len(h) > 240 or re.match(r"^(?:\d+[. ]|таблица|содержание)", h):
        return None
    h = re.split(r"\s+толщиной\s+\d|\s+под отделку", h)[0]
    m = re.fullmatch(r"кирпичная кладка (.+) стен", h)
    if m:
        return "кладка " + m[1] + " кирпичных стен"
    return h if len(h) < 105 and not h.startswith(("потребность", "сводная")) else None


def rank_hints(data: dict[str, list[str]], source: str, limit: int) -> list[str]:
    def stems(s: str) -> set[Any]:
        return {word[:5] for word in re.findall("[а-яёa-z]{4,}", name_form(s))}

    terms = stems(source)
    scored = []
    for label, aliases in data.items():
        scores = []
        for a in (label, *aliases):
            tok = stems(a)
            if tok and tok <= terms:
                scores.append(len(tok))
        if scores:
            scored.append((-max(scores), label))
    return [s for _, s in sorted(scored)[:limit]]


def hints(method: str, row: Record) -> Record:
    if method == "B0":
        return {}
    general = read_config(GENERAL)
    refs: Record = {"general": {**load_dictionary("general"), **general}}
    if method == "B2":
        text = clean_pdf(row["text"])
        src = (row.get("context") or "") + " " + text
        data = read_config(TERMS)
        refs["works"] = rank_hints(data["works"], src, 6)
        for k in KINDS:
            names = {}
            for d in (load_dictionary("construction"), load_dictionary("masonry"), data):
                names.update(d.get("resources", {}).get(k, {}))
            refs[k] = rank_hints(names, text, 10)
        refs["example"] = "Подача груза краном на поддоне: equipment — кран, поддон."
    return refs


@cache
def raw_pages() -> dict[tuple[Any, int], tuple[str, str | Any, list[int]]]:
    mapping = json.loads(Path("configs/corpus_map.json").read_text(encoding="utf-8"))
    result = {}
    for doc, filename in mapping.items():
        parts = re.split(
            r"--- PDF PAGE (\d+) ---", (Path("data/corpus") / filename).read_text(encoding="utf-8")
        )
        for n, raw in zip(parts[1::2], parts[2::2], strict=True):
            tokens = list(re.finditer(r"\S+", raw))
            normalized = " ".join(t.group() for t in tokens)
            offsets = []
            for i, t in enumerate(tokens):
                if i:
                    offsets.append(t.start() - 1)
                offsets.extend(range(t.start(), t.end()))
            result[doc, int(n)] = (normalized, raw, offsets)
    return result


def source_context(row: Record) -> Record:
    loc = row.get("text_locator")
    if not loc:
        return {}
    text, raw, offsets = raw_pages()[loc["doc_id"], loc["page"]]
    a, b = loc["start"], loc["end"]
    if text[a:b] != row["text"]:
        raise ValueError("Source locator mismatch: " + row["fragment_id"])
    # Preserve physical line boundaries and column whitespace, never invent cells.
    layout = raw[offsets[a] : offsets[b - 1] + 1]

    def neighbor(x: int, y: int) -> Record:
        return dict(page=loc["page"], start=x, end=y, text=text[x:y])

    # Column candidates are literal whitespace-separated cells, not inferred values.
    lines = []
    for line in layout.splitlines():
        if line.strip():
            cells = [c.strip() for c in re.split(r"\t+| {2,}", line.strip()) if c.strip()]
            lines.append({"text": line.strip(), "cells": cells})
    return dict(
        layout=layout,
        layout_rows=lines,
        preceding=neighbor(max(0, a - 650), a),
        following=neighbor(b, min(len(text), b + 350)),
    )


def audit_gold(rows: list[Record], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pages = raw_pages()
    records = []
    total = 0
    for row in rows:
        validate_fragment(row)
        segments(row)
        locs = [row["text_locator"], *row.get("context_locators", [])]
        for rel in row["relations"]:
            total += 1
            locs.append(rel["evidence_locator"])
        for loc in locs:
            text = pages[loc["doc_id"], loc["page"]][0]
            if text[loc["start"] : loc["end"]] != loc["quote"]:
                raise ValueError("Invalid locator: " + row["fragment_id"])
        for i, rel in enumerate(row["relations"]):
            flags = []
            if reason(rel["quote"]):
                flags.append("possible_non_assertion")
            name = rel["resource"]["name"]
            if not set(re.findall(r"[а-яё]{3,}", name.lower())) & set(
                re.findall(r"[а-яё]{3,}", rel["quote"].lower())
            ):
                flags.append("lexical_mismatch_check_inflection")
            records.append(
                dict(
                    fragment_id=row["fragment_id"],
                    index=i,
                    relation=rel,
                    context=row.get("context"),
                    flags=flags,
                    semantic_review=row.get("semantic_review", {}).get("status", "pending"),
                )
            )
        if not row["relations"]:
            records.append(
                dict(
                    fragment_id=row["fragment_id"],
                    index=None,
                    text=row["text"],
                    semantic_review=row.get("semantic_review", {}).get(
                        "status", "pending_negative"
                    ),
                )
            )
    atomic(out / "review_queue.jsonl", records)
    from collections import Counter

    summary = dict(
        fragments=len(rows),
        relations=total,
        locator_checks="passed",
        semantic_review=dict(
            Counter(r.get("semantic_review", {}).get("status", "pending") for r in rows)
        ),
        independent_expert_confirmed=False,
        gold_modified=False,
    )
    atomic(out / "summary.json", summary)
    print(summary)


def main_context(row: Record) -> str | None:
    ctx = row.get("context") or ""
    # Only one work title, never repeat the same text twice in JSON.
    title = heading(ctx)
    if not title:
        match = re.search(r"возведени[ея] типового этажа секци[ий]\s*№?\s*([\d, ]+)", ctx, re.I)
        if match:
            title = "возведение типового этажа секций " + match[1].strip(" ,")
    return title


def select_examples(rows: list[Record], phase: str) -> list[Record]:
    bank = read_config(FEWSHOT)
    kinds = {s["kind"] for s in rows}
    keys = []
    # Rare or incomplete rows first. Never choose by annotation or model output.
    if any(isinstance(s["content"], dict) and s["content"].get("partial") for s in rows):
        keys.append("partial")
    for kind, key in (
        ("quality_control", "quality_control"),
        ("labor_norm", "labor_norm"),
        ("labor_graph", "labor_graph"),
        ("materials_per_m3", "materials_per_m3"),
        ("materials", "materials"),
        ("equipment", "equipment"),
        ("work_volume", "work_volume"),
    ):
        if kind in kinds:
            keys.append(key)
    prose = " ".join(s["quote"] for s in rows if isinstance(s["content"], str))
    if re.search(r"подач|перегруз|транспорт|достав|перемещ", prose, re.I):
        keys.append("transport_aid")
    if re.search(r"демонт|сняти|снима|разбор", prose, re.I):
        keys.append("removal_object")
    if re.search(r"инструмент\w*\s+для", prose, re.I):
        keys.insert(0, "tool_caption")
    if re.search(r"порядовк|причальн|контрол|провер", prose, re.I):
        keys.insert(0, "control_aid")
    if re.search(r"ГОСТ|диаметр|марка|разряд", prose, re.I):
        keys.append("specifications")
    if re.search(r"кладк", prose, re.I):
        keys.append("main_scope")
    if any(isinstance(s["content"], str) and s["kind"] != "non_assertion" for s in rows):
        keys.append("shared_resource")
    if not keys:
        keys.append("negative")
    if len(keys) == 1 and keys[0] != "negative":
        keys.append("negative")
    return [bank[k][phase] for k in dict.fromkeys(keys)][:2]


def prompt(
    row: Record,
    method: str,
    review: bool = False,
    draft: list[Record] | None = None,
    phase: str | None = None,
    inventory: Record | None = None,
) -> str:
    rows = segments(row)
    data: Record = {
        "spans": {s["span"]: s["content"] for s in rows if s["kind"] != "non_assertion"}
    }
    title = main_context(row)
    if title:
        data["main_work"] = title
    ctx = row.get("context") or ""
    if ctx and not title and not any(s.get("prior_operation") for s in rows):
        data["work_context"] = clean_pdf(ctx)[:450]
    if row.get("target_norm_code"):
        data["target_norm_code"] = row["target_norm_code"]
    if method == "B2":
        candidates = [dict(span=s["span"], **c) for s in rows for c in role_hints(s["quote"])]
        if candidates:
            data["resource_role_candidates"] = candidates
    if inventory is not None:
        data["inventory"] = inventory
    if review:
        data["draft"] = [
            dict(
                x,
                id=i,
                origin="inventory_recovery" if x.get("edge_uid", "").startswith("I") else "primary",
            )
            for i, x in enumerate(draft or [], 1)
        ]
        data["unlinked_ids"] = uncovered(inventory or {}, draft or [])
    phase = phase or ("review" if review else "primary")
    parts = [PROMPT.read_text(encoding="utf-8").strip()]
    if method != "B0":
        parts.append(
            "Словари только для интерпретации. "
            + json.dumps(hints(method, row), ensure_ascii=False, separators=(",", ":"))
        )
    parts.append(
        (INVENTORY if phase == "inventory" else REVIEW if review else PRIMARY)
        .read_text(encoding="utf-8")
        .strip()
    )
    examples = select_examples(rows, phase)
    parts.append(
        "Учебные примеры (отдельны от текущего входа). "
        + json.dumps(examples, ensure_ascii=False, separators=(",", ":"))
    )
    parts.append(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(parts)


def entity_supported(row: Record, element: Record, kind: str, chunk: Record) -> bool:
    title = main_context(row)
    context = row.get("context") or ""
    if not grounded(element, kind, chunk, title, context):
        return False
    from nir_project.core.grounding import nums

    name_values = nums(element["name"])
    if name_values:
        source = chunk["quote"]
        content = chunk["content"]
        if isinstance(content, dict):
            cells = content["cells"]
            if kind in ("material", "equipment") and kind in cells:
                source = " ".join(str(cells.get(k, "")) for k in (kind, "brand", "model"))
        if kind == "work":
            source += " " + (title or context)
        if chunk.get("prior_operation") and kind in ("work", "labor", "equipment"):
            source += " " + chunk["prior_operation"]["text"]
        if not set(name_values).issubset(nums(source)):
            return False
    return True


def checked_inventory(reply: Record, row: Record) -> Record:
    obj = json_answer(reply)
    parts = {s["span"]: s for s in segments(row)}
    result: Record = {"works": [], "resources": [], "links": [], "rejected": []}
    ids = {}
    for key in ("works", "resources"):
        if not isinstance(obj.get(key), list):
            result["rejected"].append({"kind": key, "reason": "missing or invalid array"})
            result["invalid"] = True
            continue
        for i, item in enumerate(obj[key], 1):
            try:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("name"), str)
                    or not item["name"].strip()
                    or type(item.get("span")) is not int
                    or item["span"] not in parts
                ):
                    raise ValueError("invalid inventory entity")
                kind = "work" if key == "works" else item.get("type")
                if (
                    not isinstance(kind, str)
                    or (key == "resources" and kind not in KINDS)
                    or (key == "works" and kind != "work")
                ):
                    raise ValueError("invalid inventory type")
                item = dict(item)
                if kind == "work" and item["name"] == "@":
                    item["name"] = main_context(row) or ""
                if not entity_supported(row, item, kind, parts[item["span"]]):
                    raise ValueError("unsupported inventory entity")
                ident = ("W" if key == "works" else "R") + str(i)
                original = item.get("id", ident)
                if not isinstance(original, (str, int)) or (key, str(original)) in ids:
                    raise ValueError("duplicate or invalid inventory id")
                ids[key, str(original)] = ident
                result[key].append(
                    {k: v for k, v in item.items() if k in ("name", "span", "type", "mention")}
                    | {"id": ident}
                )
            except (ValueError, TypeError, KeyError) as e:
                result["rejected"].append({"kind": key, "index": i, "reason": str(e)})
    for i, link in enumerate(
        obj.get("links", []) if isinstance(obj.get("links", []), list) else [{}], 1
    ):
        try:
            w = ids["works", str(link["work_id"])]
            r = ids["resources", str(link["resource_id"])]
            work = next(x for x in result["works"] if x["id"] == w)
            res = next(x for x in result["resources"] if x["id"] == r)
            if work["span"] != res["span"]:
                raise ValueError("cross-row link needs explicit source evidence")
            candidate = dict(work_id=w, resource_id=r)
            if candidate not in result["links"]:
                result["links"].append(candidate)
        except (ValueError, TypeError, KeyError) as e:
            result["rejected"].append({"kind": "link", "index": i, "reason": str(e)})
    return result


def _legacy_table_inventory(row: Record, inventory: Record) -> Record:
    """Literal table cells supply candidates even if model inventory is empty.
    Every added edge has a row-local source, never a reference annotation.
    """
    from nir_project.core.grounding import match_words, nums

    out = {
        **inventory,
        "works": list(inventory.get("works", [])),
        "resources": list(inventory.get("resources", [])),
        "links": list(inventory.get("links", [])),
    }
    for seg in segments(row):
        content = seg["content"]
        if not isinstance(content, dict) or seg["kind"] == "non_assertion":
            continue
        c = content["cells"]
        n = seg["span"]
        kind = seg["kind"]
        candidates = []
        if kind in ("materials", "materials_per_m3") and c.get("material"):
            candidates.append(("material", c["material"]))
        if kind == "equipment" and c.get("equipment") and not str(c["equipment"]).isdigit():
            candidates.append(("equipment", c["equipment"]))
        if kind == "labor_graph":
            performers = re.findall(r"Каменщик\s*[КK]\s*[-–]\s*\d+", c.get("performers", ""), re.I)
            if performers:
                candidates.append(("labor", "каменщик"))
            if c.get("labor_cost_person_min"):
                candidates.append(("norm", "затраты труда"))
        if kind == "labor_norm" and c.get("labor_cost_person_hour"):
            values = nums(c["labor_cost_person_hour"])
            if len(values) > 1:
                generic = [x for x in out["resources"] if x["span"] == n and x["type"] == "norm"]
                old_ids = {x["id"] for x in generic}
                prior_work_ids = {x["work_id"] for x in out["links"] if x["resource_id"] in old_ids}
                local_works = [x for x in out["works"] if x["span"] == n]
                if not prior_work_ids and len(local_works) == 1:
                    prior_work_ids = {local_works[0]["id"]}
                if (
                    not prior_work_ids
                    and c.get("operation")
                    and not c["operation"].lower().startswith("то же")
                ):
                    work = {"id": f"TW{n}", "span": n, "name": c["operation"], "origin": "pdf_cell"}
                    out["works"].append(work)
                    prior_work_ids = {work["id"]}
                out["resources"] = [x for x in out["resources"] if x["id"] not in old_ids]
                out["links"] = [x for x in out["links"] if x["resource_id"] not in old_ids]
                generated = []
                for j, q in enumerate(values, 1):
                    res = {
                        "id": f"TR{n}_norm_{j}",
                        "span": n,
                        "type": "norm",
                        "name": "затраты труда",
                        "quantity": q,
                        "unit": "чел.-ч",
                        "origin": "pdf_cell",
                        "component": j,
                    }
                    out["resources"].append(res)
                    generated.append(res["id"])
                    out["links"].extend(
                        {"work_id": w, "resource_id": res["id"]} for w in sorted(prior_work_ids)
                    )
                out.setdefault("expansions", []).append({"from": sorted(old_ids), "to": generated})
            else:
                candidates.append(("norm", "затраты труда"))
        if not candidates:
            continue
        work_label: str | None = (
            c.get("operation") if kind in ("labor_graph", "labor_norm") else main_context(row)
        )
        if work_label and work_label.lower().startswith("то же"):
            work_label = None
        w = None
        if work_label:
            w = next(
                (
                    x
                    for x in out["works"]
                    if x["span"] == n
                    and (match_words(x["name"], work_label) or match_words(work_label, x["name"]))
                ),
                None,
            )
            if not w:
                w = {"id": f"TW{n}", "span": n, "name": work_label, "origin": "pdf_cell"}
                out["works"].append(w)
        for typ, name in candidates:
            found_resource: Record | None = next(
                (
                    x
                    for x in out["resources"]
                    if x["span"] == n
                    and x["type"] == typ
                    and (match_words(x["name"], name) or match_words(name, x["name"]))
                ),
                None,
            )
            if not found_resource:
                found_resource = {
                    "id": f"TR{n}_{typ}",
                    "span": n,
                    "name": name,
                    "type": typ,
                    "origin": "pdf_cell",
                }
                out["resources"].append(found_resource)
            if w:
                edge = {"work_id": w["id"], "resource_id": found_resource["id"]}
                if edge not in out["links"]:
                    out["links"].append(edge)
    # For a structured row only, the column heading establishes a local
    # relation for a validated inventory resource and a unique local work.
    # Do NOT bind arbitrary prose mentions or goods being transported.
    column_roles = {
        "quality_control": {"labor": "performers", "equipment": "method_and_tools"},
        "labor_graph": {"labor": "performers", "norm": "labor_cost_person_min"},
        "labor_norm": {"norm": "labor_cost_person_hour"},
        "materials": {"material": "material"},
        "materials_per_m3": {"material": "material"},
        "equipment": {"equipment": "equipment"},
    }
    for seg in segments(row):
        if seg["kind"] not in column_roles or not isinstance(seg["content"], dict):
            continue
        n = seg["span"]
        cells = seg["content"]["cells"]
        local_works = [x for x in out["works"] if x["span"] == n]
        if len(local_works) != 1:
            continue
        for r in out["resources"]:
            if r["span"] != n:
                continue
            column = column_roles[seg["kind"]].get(r["type"])
            if not column or not cells.get(column):
                continue
            if r["type"] != "norm" and not match_words(r["name"], cells[column]):
                continue
            edge = {"work_id": local_works[0]["id"], "resource_id": r["id"]}
            if edge not in out["links"]:
                out["links"].append(edge)
                out.setdefault("column_links", []).append(edge)
    return out


def add_table_inventory(row: Record, inventory: Record) -> Record:
    from nir_project.core.table_roles import enrich_inventory

    return enrich_inventory(row, _legacy_table_inventory(row, inventory))


def same_name(a: str, b: str, kind: str | None = None) -> bool:
    return (
        normalize_name(a, kind) == normalize_name(b, kind) if kind else name_form(a) == name_form(b)
    )


def assign_ids(item: Record, inventory: Record) -> Record:
    x = dict(item)
    for field, key, kind in (
        ("work_id", "works", None),
        ("resource_id", "resources", x.get("type")),
    ):
        name_field = "work" if field == "work_id" else "name"
        if x.get(field):
            ent = next((e for e in inventory.get(key, []) if e["id"] == x[field]), None)
            if ent is None or ent["span"] != x.get("span"):
                raise ValueError("invalid entity reference")
            if name_field in x and not same_name(x[name_field], ent["name"], kind):
                raise ValueError("entity id/name conflict")
            x[name_field] = ent["name"]
            if field == "resource_id":
                if x.get("type", ent["type"]) != ent["type"]:
                    raise ValueError("entity id/type conflict")
                x["type"] = ent["type"]
                if "quantity" in ent and ent.get("origin") == "pdf_cell":
                    x["quantity"] = ent["quantity"]
                    x["unit"] = ent["unit"]
                if ent.get("mention"):
                    x.setdefault("mention", ent["mention"])
        else:
            matches = [
                e
                for e in inventory.get(key, [])
                if e["span"] == x.get("span")
                and name_field in x
                and same_name(e["name"], x[name_field], kind)
                and (field == "work_id" or e["type"] == x.get("type"))
            ]
            if len(matches) > 1 and field == "resource_id" and x.get("quantity") is not None:
                try:
                    q = float(str(x["quantity"]).replace(",", "."))
                except (ValueError, TypeError):
                    q = None
                matches = [e for e in matches if e.get("quantity") == q]
            if len(matches) == 1:
                x[field] = matches[0]["id"]
    return x


def uncovered(inventory: Record, draft: list[Record]) -> list[Record]:
    # Report missing resources, works and explicit candidate edges separately.
    # No Cartesian product: distinct works in one sentence need explicit binding.
    linked = {(x.get("work_id"), x.get("resource_id")) for x in draft}
    missing = []
    for key, field in (("resources", "resource_id"), ("works", "work_id")):
        for entity in inventory.get(key, []):
            if not any(x.get(field) == entity["id"] for x in draft):
                missing.append({"kind": key, "id": entity["id"]})
    for link in inventory.get("links", []):
        if (link["work_id"], link["resource_id"]) not in linked:
            missing.append({"kind": "link", **link})
    return missing


def recover_links(
    row: Record, method: str, inventory: Record, primary: Record
) -> tuple[Record, list[Record]]:
    """Promote explicit candidate pairs only; validate every resulting relation again.
    An unlinked entity is NOT evidence for any arbitrary pair.
    """
    work = {x["id"]: x for x in inventory.get("works", [])}
    resource = {x["id"]: x for x in inventory.get("resources", [])}
    draft = primary["draft"]
    candidates: list[Record] = []
    for missing in uncovered(inventory, draft):
        if missing["kind"] != "link":
            continue
        w, r = work[missing["work_id"]], resource[missing["resource_id"]]
        if w["span"] != r["span"]:
            continue
        candidates.append(
            {
                "span": r["span"],
                "work_id": w["id"],
                "resource_id": r["id"],
                "edge_uid": "I" + str(len(candidates) + 1),
            }
        )
    if not candidates:
        return primary, []
    # Existing draft identities are retained; all candidates pass the same parser.
    combined = parse(
        row,
        {
            "raw": json.dumps({"items": draft + candidates}, ensure_ascii=False),
            "finish_reason": "stop",
        },
        method,
        inventory=inventory,
        preserve_ids=True,
    )
    found = [x for x in combined["draft"] if x["edge_uid"].startswith("I")]
    if not found and combined["draft"] == primary["draft"]:
        return primary, []
    return combined, found


def flatten(answer: Record) -> list[Record]:
    items = answer.get("items")
    if not isinstance(items, list):
        raise ValueError("missing items")
    flat: list[Record] = []
    for entry in items:
        if not isinstance(entry, dict):
            flat.append({})
            continue
        if "type" in entry and "name" in entry:
            flat.append(entry)
            continue
        before = len(flat)
        for k in KINDS:
            values = entry.get(k, [])
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list):
                flat.append({})
                continue
            for value in values:
                obj = value if isinstance(value, dict) else {"name": value}
                flat.append(
                    {**obj, "span": entry.get("span"), "work": entry.get("work"), "type": k}
                )
        if len(flat) == before:
            flat.append({})
    return flat


def supported_update(original: Record, edit: Record, chunk: Record) -> bool:
    from nir_project.core.grounding import match_words, nums

    evidence = edit["evidence"]
    # Table changes must agree with the source-derived properties, not merely a quote.
    if isinstance(chunk["content"], dict):
        corrected = table_properties(original, chunk)
        for k in EXTRA:
            if (
                k in edit
                and edit[k] != original.get(k)
                and (k not in corrected or edit[k] != corrected[k])
            ):
                return False
        return True
    # In prose, an exact quotation is necessary but insufficient. Require
    # the particular resource/work and an adjacent literal value.
    changes = {k: edit[k] for k in EXTRA if k in edit and edit[k] != original.get(k)}
    if not changes:
        return True
    for k, value in changes.items():
        name = original["work"] if k.startswith("work_") else original["name"]
        if not match_words(name, evidence):
            return False
        if k in ("grade", "count", "quantity", "per_quantity", "work_quantity"):
            try:
                wanted = float(str(value).replace(",", "."))
            except (TypeError, ValueError):
                return False
            if wanted not in nums(evidence):
                return False
            # A different number elsewhere in the same quote is not enough.
            # Only unambiguous single numerical value is accepted.
            if len(set(nums(evidence))) != 1:
                return False
            # Prose quantities need immediate proximity to a resource/work token.
            # Do not accept an unrelated number in a long quotation.
            from nir_project.core.grounding import similar, tokens

            words = tokens(evidence)
            name_words = [w for w in tokens(name) if len(w) >= 3 and not w.isdigit()]
            # decimal values appear as multiple tokens: require a contiguous
            # number expression and the named entity no more than one word away.
            matches = list(re.finditer(r"(?<!\d)\d+(?:[.,]\d+)?", evidence))
            anchored = False
            for number in matches:
                if float(number.group().replace(",", ".")) != wanted:
                    continue
                left, right = (
                    tokens(evidence[: number.start()])[-2:],
                    tokens(evidence[number.end() :])[:2],
                )
                if any(similar(w, t) for w in name_words for t in left + right):
                    anchored = True
            if not anchored or not words:
                return False
            if k == "grade" and not re.search(r"разряд", evidence, re.I):
                return False
        else:
            # Units, structured attributes and denominators need stronger
            # typed grounding than a substring; leave unchanged for adjudication.
            return False
    return True


def edits(
    answer: Record, base: list[Record], chunks: dict[int, Record]
) -> tuple[list[Record], list[Record]]:
    if not any(k in answer for k in ("add", "update", "drop", "flag")):
        raise ValueError("review schema")
    additions, updates, drops = (answer.get(k, []) for k in ("add", "update", "drop"))
    if not all(isinstance(v, list) for v in (additions, updates, drops)):
        raise ValueError("bad edit lists")
    out = [x.copy() for x in base]
    audit = []

    def index(i: object) -> int:
        if type(i) is not int or not 1 <= i <= len(base):
            raise ValueError("unknown draft id")
        return i - 1

    remove = set()
    for d in drops:
        try:
            i = index(d["id"])
            original = base[i]
            q = chunks[original["span"]]["quote"]
            evidence = d.get("evidence")
            if not isinstance(evidence, str) or not evidence.strip() or evidence not in q:
                raise ValueError("deletion evidence absent")
            duplicate = any(
                j != i
                and j not in remove
                and {k: v for k, v in x.items() if k != "edge_uid"}
                == {k: v for k, v in original.items() if k != "edge_uid"}
                for j, x in enumerate(base)
            )
            prohibited = reason(q) == "prohibition"
            if not (
                (duplicate and d.get("reason") == "duplicate")
                or (prohibited and d.get("reason") == "prohibition")
            ):
                raise ValueError("semantic deletion requires independent verification")
            remove.add(i)
            audit.append(
                {"id": i + 1, "decision": "removed", "reason": d["reason"], "evidence": evidence}
            )
        except (ValueError, TypeError, KeyError) as e:
            audit.append({"decision": "retained", "edit": d, "reason": str(e)})
    for d in updates:
        try:
            i = index(d["id"])
            if i in remove:
                raise ValueError("conflicting edit")
            if any(
                k in d and d[k] != base[i].get(k)
                for k in (
                    "work",
                    "name",
                    "type",
                    "span",
                    "work_id",
                    "resource_id",
                    "conditions",
                    "variant_id",
                )
            ):
                raise ValueError(
                    "relation identity immutable; propose a separate evidenced addition"
                )
            q = chunks[base[i]["span"]]["quote"]
            evidence = d.get("evidence")
            if not isinstance(evidence, str) or not evidence or evidence not in q:
                raise ValueError("update evidence absent")
            if not supported_update(base[i], d, chunks[base[i]["span"]]):
                raise ValueError("edit value not grounded in corresponding evidence")
            out[i].update(
                {k: d[k] for k in EXTRA if k in d and k not in ("conditions", "variant_id")}
            )
            audit.append({"id": i + 1, "decision": "updated", "evidence": evidence})
        except (ValueError, TypeError, KeyError) as e:
            audit.append({"decision": "retained", "edit": d, "reason": str(e)})
    flags = answer.get("flag", [])
    if isinstance(flags, list):
        for flag in flags:
            try:
                i = index(flag["id"])
                evidence = flag["evidence"]
                if (
                    not isinstance(evidence, str)
                    or not evidence
                    or evidence not in chunks[base[i]["span"]]["quote"]
                ):
                    raise ValueError("flag evidence absent")
                if not isinstance(flag.get("reason"), str) or not flag["reason"].strip():
                    raise ValueError("flag reason absent")
                audit.append(
                    {
                        "id": i + 1,
                        "decision": "needs_adjudication",
                        "reason": flag["reason"],
                        "evidence": evidence,
                    }
                )
            except (ValueError, KeyError, TypeError) as e:
                audit.append({"decision": "retained", "reason": str(e)})
    return [x for i, x in enumerate(out) if i not in remove] + [
        dict(x, edge_uid=f"R{j + 1}") if isinstance(x, dict) else x for j, x in enumerate(additions)
    ], audit


def parse(
    row: Record,
    reply: Record,
    method: str = "B0",
    base: list[Record] | None = None,
    inventory: Record | None = None,
    preserve_ids: bool = False,
) -> Record:
    chunks = {s["span"]: s for s in segments(row)}
    inv = inventory or {}
    rejected = []
    filtered = []
    repairs = []
    accepted: list[Record] = []
    rels = []
    seen: dict[str, int] = {}
    edit_audit: list[Record] = []
    attribute_audit: list[Record] = []
    before_validation = []
    try:
        answer = json_answer(reply)
        if base is None:
            flat = answer.get("items")
            if not isinstance(flat, list):
                raise ValueError("missing items")
        else:
            flat, edit_audit = edits(answer, base, chunks)
    except (ValueError, TypeError, KeyError, RecursionError) as e:
        return {
            **prediction_record(row, []),
            "status": "invalid_response",
            "error_detail": str(e)[:160],
            "draft": [],
            "filtered": [],
            "repairs": [],
            "rejected_relations": [],
            "edit_audit": [],
        }
    for i, element in enumerate(flat):
        try:
            if not isinstance(element, dict):
                raise ValueError("invalid item")
            x = {
                k: element[k]
                for k in BASIC_FIELDS
                + EXTRA
                + ("work_id", "resource_id", "mention", "work_mention")
                if k in element
            }
            n = x.get("span")
            if isinstance(n, str) and re.fullmatch(r"[1-9]\d{0,4}", n):
                n = int(n)
            if type(n) is not int or n not in chunks:
                raise ValueError("invalid span")
            x["span"] = n
            chunk = chunks[n]
            q = chunk["quote"]
            if chunk["kind"] == "non_assertion" or reason(q) in (
                "contents",
                "prohibition",
                "title",
            ):
                filtered.append({"reason": "non_assertion", "item": x})
                continue
            if x.get("work") == "@":
                x["work"] = main_context(row)
            x = assign_ids(x, inv)
            if not all(
                isinstance(x.get(k), str) and x[k].strip() for k in ("work", "name", "type")
            ):
                raise ValueError("missing work, name or type")
            if x["type"] not in KINDS:
                raise ValueError("invalid type")
            if not entity_supported(
                row, dict(name=x["work"], mention=x.get("work_mention")), "work", chunk
            ):
                raise ValueError("unsupported work")
            original_type = x["type"]
            content = chunk["content"]
            source_cells = content.get("cells", {}) if isinstance(content, dict) else {}
            correction = type_conflict(x["name"], original_type, q, source_cells, method)
            if correction:
                x["type"] = correction["corrected_type"]
                repairs.append(
                    {"index": i, "reason": "resource_type_correction", **correction, "evidence": q}
                )
            if not entity_supported(row, x, x["type"], chunk):
                raise ValueError("unsupported resource")
            excluded = excluded_role(x["work"], x["name"], x["type"], q)
            if excluded:
                filtered.append({"reason": excluded, "item": x})
                continue
            if chunk["kind"] == "labor_norm" and re.match(
                r"^то же\b", str(source_cells.get("operation", "")), re.I
            ):
                local = str(source_cells.get("operation", ""))
                prior = (chunk.get("prior_operation") or {}).get("text", "")
                if not re.search(r"\bподача\b", prior, re.I):
                    raise ValueError("unresolved continuation operation")
                from nir_project.core.grounding import match_words

                cargo = re.split(
                    r"\s+(?:до|по|при|на поддон)\b",
                    re.sub(r"^то же\s*", "", local, flags=re.I),
                    maxsplit=1,
                    flags=re.I,
                )[0].strip()
                if not cargo or not match_words(cargo, x["work"]):
                    raise ValueError("continuation must identify the current cargo")
                if x["type"] == "material":
                    raise ValueError("transport cargo is not consumed material")
                if x["type"] == "labor" and not match_words(x["name"], local):
                    raise ValueError("performer not stated in current row")
                for field in (
                    "count",
                    "quantity",
                    "per_quantity",
                    "per_unit",
                    "work_quantity",
                    "work_unit",
                    "grade",
                ):
                    if x["type"] != "norm" or field != "quantity":
                        x.pop(field, None)
            if globals().get("_v18_3_installed"):
                from nir_project._engine.strict_attributes import ANAPHORA

                # Adjacent clauses are admissible only for explicit continuation of
                # the same operation; never borrow table rows or arbitrary numbers.
                context = []
                if chunk["kind"] == "prose":
                    for adjacent in (chunks.get(n + 1),):
                        if (
                            adjacent
                            and adjacent["kind"] == "prose"
                            and ANAPHORA.search(adjacent["quote"])
                        ):
                            context.append(adjacent["quote"])
                before_attrs = {k: x.get(k) for k in EXTRA if k in x}
                if globals().get("_v18_4_installed"):
                    from nir_project._engine.context_graph import scoped_chunk

                    scoped = scoped_chunk(row, x, chunk, chunks, inv)
                    if globals().get("_v18_6_installed"):
                        from nir_project._engine.relation_validation import validate

                        x, decisions = validate(x, scoped)
                        attribute_audit.extend(dict(d, index=i, span=n) for d in decisions)
                    else:
                        x = table_properties(x, scoped)
                else:
                    x = table_properties(
                        x, dict(chunk, work_context=row.get("context"), condition_context=context)
                    )
                for field, prior in before_attrs.items():
                    if field != "variant_id" and prior is not None and prior != x.get(field):
                        repairs.append(
                            {
                                "index": i,
                                "reason": "source_attribute_revalidated",
                                "field": field,
                                "before": prior,
                                "after": x.get(field),
                            }
                        )
            else:
                x = table_properties(x, chunk)
            content = chunk["content"]
            if isinstance(content, dict):
                cells = content["cells"]
                if (
                    chunk["kind"] in ("materials", "materials_per_m3", "equipment")
                    and x["type"] in ("material", "equipment")
                    and (
                        "quantity" not in cells
                        or "quantity" in content.get("incomplete_columns", [])
                    )
                ):
                    for field in ("count", "quantity", "per_quantity", "per_unit"):
                        if field in x:
                            repairs.append(
                                {
                                    "index": i,
                                    "reason": "quantity absent or incomplete in PDF cell",
                                    "field": field,
                                }
                            )
                            x.pop(field)
            if chunk["kind"] == "labor_norm" and x["type"] != "norm":
                for field in (
                    ("quantity", "unit", "per_quantity", "per_unit")
                    if globals().get("_v18_installed")
                    else ("count", "quantity", "unit", "per_quantity", "per_unit")
                ):
                    if field in x:
                        repairs.append(
                            {
                                "index": i,
                                "reason": "labor_table_work_quantity_not_resource_quantity",
                                "field": field,
                            }
                        )
                        x.pop(field)
            raw_item = dict(
                x,
                edge_uid=element.get("edge_uid", f"E{i + 1}")
                if base is not None or preserve_ids
                else f"E{i + 1}",
            )
            raw_item["type"] = original_type
            wp = work_parts(x["work"], main_context(row), chunk["kind"] == "prose", q)
            cells = content.get("cells", {}) if isinstance(content, dict) else {}
            rp = resource_parts(
                x["name"],
                x["type"],
                q,
                cells if x["type"] in ("material", "equipment") and x["type"] in cells else {},
                x.get("mention"),
            )
            if correction:
                rp["type_correction"] = correction
            if x["type"] == "labor" and rp["technical_characteristics"].get("grade"):
                match = re.search(r"\d+", rp["technical_characteristics"]["grade"])
                if match and not x.get("grade") and not globals().get("_v18_installed"):
                    x["grade"] = int(match.group())
            x["work"] = wp["canonical_name"]
            x["name"] = rp["canonical_name"]
            if method != "B0":
                x["name"] = read_config(GENERAL)["aliases"].get(name_form(x["name"]), x["name"])
            if method == "B2":
                x["name"] = resource_name(
                    x["name"], x["type"], (row.get("context") or "") + " " + q
                )
                x["work"] = work_name(x["work"], row.get("context"))
                if (
                    x["type"] == "equipment"
                    and x["name"] in ("ящик", "ящики")
                    and re.search(r"раствор", q, re.I)
                    and re.search(r"в ящик", q, re.I)
                ):
                    x["name"] = "ящик для раствора"
            one = parse_compact(
                row,
                {
                    "finish_reason": "stop",
                    "raw": json.dumps({"items": [dict(x, quote=q)]}, allow_nan=False),
                },
            )
            if not one["relations"]:
                raise ValueError(one["rejected_relations"][0]["reason"])
            rel = one["relations"][0]
            key = json.dumps(
                [
                    n,
                    rel["work"],
                    rel["resource"],
                    rp["brand"],
                    rp["model"],
                    rp["technical_characteristics"],
                    rel["conditions"],
                    rel["variant_id"],
                    x.get("resource_id") if "_norm_" in str(x.get("resource_id", "")) else None,
                ],
                sort_keys=True,
            )
            if key in seen:
                previous = accepted[seen[key]]
                if all(
                    not previous.get(field)
                    or not raw_item.get(field)
                    or previous[field] == raw_item[field]
                    for field in ("work_id", "resource_id")
                ):
                    for field in ("work_id", "resource_id"):
                        if not previous.get(field) and raw_item.get(field):
                            previous[field] = raw_item[field]
                continue
            seen[key] = len(accepted)
            accepted.append(raw_item)
            wp["canonical_name"] = rel["work"]["name"]
            rp["canonical_name"] = rel["resource"]["name"]
            rel["work"].update(wp)
            rel["resource"].update(rp)
            rels.append(rel)
            if globals().get("_v18_6_installed"):
                from copy import deepcopy

                from nir_project.core.schema import normalize_representation

                raw_rel = deepcopy(rel)
                for field in ("grade", "count", "quantity", "unit", "per_quantity", "per_unit"):
                    raw_rel["resource"][field] = before_attrs.get(field)
                raw_rel["work"]["attributes"] = before_attrs.get("attributes") or {}
                raw_rel["work"]["quantity"] = before_attrs.get("work_quantity")
                raw_rel["work"]["unit"] = before_attrs.get("work_unit")
                raw_rel["conditions"] = before_attrs.get("conditions")
                try:
                    before_validation.append(normalize_representation(raw_rel))
                except (ValueError, TypeError, KeyError, AttributeError):
                    attribute_audit.append(dict(index=i, status="raw_schema_invalid"))
            if globals().get("_v18_3_installed"):
                rel["source_attributes_validated"] = True
                if globals().get("_v18_4_installed"):
                    from nir_project._engine.context_graph import scoped_technical, typed_conditions

                    rel["resource"]["source_properties"] = scoped_technical(
                        x | {"name": rp.get("original_name", x["name"])}, scoped
                    )
                    rel["condition_candidates"] = typed_conditions(x, scoped)
                    if globals().get("_v18_5_installed") and isinstance(chunk["content"], dict):
                        rel["table_quality"] = {
                            "partial": bool(chunk["content"].get("partial")),
                            "unknown_columns": chunk["content"].get("incomplete_columns", []),
                            "verified_headers": chunk.get("verified_headers", []),
                        }
                source_work = next(
                    (
                        e
                        for e in inv.get("works", [])
                        if e["id"] == raw_item.get("work_id") and e.get("source_span")
                    ),
                    None,
                )
                if source_work and source_work["source_span"] in chunks:
                    origin = chunks[source_work["source_span"]]
                    rel["work_evidence"] = {
                        "span": origin["span"],
                        "quote": origin["quote"],
                        "start": origin["start"],
                        "end": origin["end"],
                    }
            if row.get("text_locator"):
                loc = row["text_locator"]
                rel["evidence_locator"] = dict(
                    doc_id=loc["doc_id"],
                    page=loc["page"],
                    start=loc["start"] + chunk["start"],
                    end=loc["start"] + chunk["end"],
                    offset_basis=loc["offset_basis"],
                    quote=q,
                )
            if isinstance(content, dict):
                from nir_project.core.table_roles import row_uid

                rel["table_row_uid"] = row_uid(row, chunk)
                if chunk["kind"] == "labor_norm" and x["type"] == "norm":
                    from nir_project.core.grounding import nums

                    costs = nums(cells.get("labor_cost_person_hour", ""))
                    times = nums(cells.get("time_norm", ""))
                    ident = x.get("resource_id", "")
                    component = re.search(r"_norm_(\d+)$", ident)
                    pos = (
                        int(component.group(1)) - 1
                        if component
                        else (0 if len(costs) == 1 else None)
                    )
                    if pos is not None and 0 <= pos < len(costs):
                        rel["norm_component"] = {
                            "index": pos + 1,
                            "labor_cost_person_hour": costs[pos],
                            "time_norm_raw": times[pos] if len(times) == len(costs) else None,
                            "work_quantity_raw": cells.get("work_quantity"),
                            "work_unit_raw": cells.get("unit"),
                        }
            if chunk.get("pdf_cells"):
                rel["pdf_evidence"] = chunk["pdf_cells"]
            if chunk.get("prior_operation"):
                rel["prior_operation_evidence"] = chunk["prior_operation"]
            repairs.extend(dict(r, index=i) for r in one["repairs"])
        except (ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError) as e:
            rejected.append({"index": i, "reason": str(e)[:150]})
    status = (
        ("partial" if rels else "invalid_response") if rejected else ("ok" if rels else "empty")
    )
    record = prediction_record(row, [])
    record["relations"] = rels
    return {
        **record,
        "status": status,
        "draft": accepted,
        "filtered": filtered,
        "repairs": repairs,
        "rejected_relations": rejected,
        "edit_audit": edit_audit,
        "attribute_audit": attribute_audit,
        "before_attribute_validation": before_validation,
    }


SOURCE = Path("data/prepared/dev120.jsonl")
ROOT = Path("results/dev120/runs")
METHODS = ("B1", "B2")


def deadline(value: str) -> datetime:
    """HH:MM means today on the user's computer. Never silently extend by 24 hours."""
    if re.fullmatch(r"[0-2]\d:[0-5]\d", value):
        value = datetime.now().date().isoformat() + "T" + value
    end = datetime.fromisoformat(value)
    if end.tzinfo is None:
        end = end.astimezone()
    if end <= datetime.now(end.tzinfo):
        raise ValueError("Cutoff has passed. Set the approved date and time explicitly.")
    return end


def atomic(path: Path, data: Record | list[Record]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".jsonl":
        if not isinstance(data, list):
            raise TypeError("JSONL requires a list of records")
        write_jsonl(temp, data)
    else:
        temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    temp.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(args: argparse.Namespace | SimpleNamespace, rows: list[Record]) -> Record:
    files = [
        SOURCE,
        Path("data/annotations/dev_source_checked.jsonl"),
        SNAPSHOT,
        Path("data/annotations/dev_review.jsonl"),
        Path("configs/semantic_policy.json"),
        PROMPT,
        PRIMARY,
        REVIEW,
        INVENTORY,
        FEWSHOT,
        GENERAL,
        PILOT,
        TERMS,
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("uv.lock"),
        Path("configs/corpus_map.json"),
        Path("configs/source_snapshot.json"),
    ]
    files += sorted(Path("configs/dictionaries").glob("*.json"))
    files += sorted(Path("src/nir_project").rglob("*.py"))
    hashes = {p.as_posix(): sha(p) for p in files}
    mapping = json.loads(Path("configs/corpus_map.json").read_text(encoding="utf-8"))
    snapshot = json.loads(Path("configs/source_snapshot.json").read_text(encoding="utf-8"))
    for filename in mapping.values():
        path = Path("data/corpus") / filename
        hashes[path.as_posix()] = sha(path)
        if hashes[path.as_posix()] != snapshot["files"][path.as_posix()]:
            raise ValueError(f"Corpus differs from snapshot: {path}")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        modified = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs", "uv.lock"],
            text=True,
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit, modified = "unknown", ["no Git metadata"]
    return dict(
        protocol="extraction-v14",
        requested_fields=list(BASIC_FIELDS + EXTRA),
        model=args.model,
        temperature=0,
        enable_thinking=False,
        max_tokens=4096,
        timeout=args.timeout,
        minimum_interval=args.interval,
        transient_retry=1,
        review_each_once=True,
        fragment_ids=[row["fragment_id"] for row in rows],
        source=SOURCE.as_posix(),
        count=len(rows),
        hashes=hashes,
        seed=load_settings().seed,
        commit=commit,
        working_tree_changes=modified,
        pr=args.pr,
    )


def init(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
        seq INTEGER PRIMARY KEY, method TEXT, fid TEXT, phase TEXT, received INTEGER, data TEXT)""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS received_once
                  ON attempts(method,fid,phase) WHERE received=1""")
    db.commit()


class PausedError(RuntimeError):
    pass


def next_allowed(value: str | None, received_at: float) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
        if math.isfinite(seconds) and seconds >= 0:
            return received_at + seconds
    except (TypeError, ValueError):
        pass
    try:
        return parsedate_to_datetime(str(value)).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def check_limit() -> None:
    latest = 0.0
    unknown = False
    for folder in (ROOT.parent / "dev120_v2_pilot", ROOT.parent / "dev120_v2"):
        for path in folder.glob("*.attempts.jsonl"):
            rows = read_jsonl(path)
            if rows and (
                rows[-1].get("http_status") == 429 or rows[-1].get("error") == "RateLimitError"
            ):
                stamp = next_allowed(rows[-1].get("retry_after"), path.stat().st_mtime)
                latest = max(latest, stamp or 0)
                unknown |= stamp is None
    marker = ROOT.parent / "transport_state" / "last_limit.json"
    if marker.exists():
        r = json.loads(marker.read_text(encoding="utf-8"))
        stamp = next_allowed(r.get("retry_after"), r["received"])
        latest = max(latest, stamp or 0)
        unknown |= stamp is None
    if latest > time.time():
        raise PausedError(f"Retry-After: wait at least until {datetime.fromtimestamp(latest)}")
    if unknown:
        print("Previous 429 without Retry-After. Only proceed after lab quota reset.", flush=True)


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
    fid = row["fragment_id"]
    key = (method, fid, phase)
    cached = db.execute(
        "SELECT data FROM attempts WHERE method=? AND fid=? AND phase=? AND received=1", key
    ).fetchone()
    if cached:
        cached_result: Record = json.loads(cached[0])
        return cached_result
    text = prompt(row, method, phase == "review", draft, phase, inventory)
    for attempt in (1, 2):
        start = time.perf_counter()
        stamp = datetime.now().astimezone().isoformat()
        print(f"  {phase}, attempt {attempt}", flush=True)
        try:
            response = send(model, text, 4096)
        except (WindowClosedError, PausedError):
            raise
        except Exception as exc:
            err = error_metadata(exc)
            record = dict(
                **err,
                fragment_id=fid,
                phase=phase,
                started=stamp,
                status="transport_error",
                elapsed_seconds=time.perf_counter() - start,
            )
            with db:
                db.execute(
                    "INSERT INTO attempts(method,fid,phase,received,data) VALUES(?,?,?,0,?)",
                    (*key, json.dumps(record, ensure_ascii=False)),
                )
            status = err.get("http_status")
            if status == 429 or err["error"] == "RateLimitError":
                atomic(
                    ROOT.parent / "transport_state" / "last_limit.json",
                    {"received": time.time(), "retry_after": err.get("retry_after")},
                )
                raise PausedError(
                    f"Rate limit. Retry-After: {err.get('retry_after', 'unknown')}. "
                    "Wait for the lab quota to reset."
                ) from None
            if err["error"] not in (
                "APIConnectionError",
                "APITimeoutError",
                "TimeoutError",
                "ConnectionError",
            ) and status not in (500, 502, 503, 504):
                raise PausedError(f"Gateway paused: {err['error']} HTTP {status}") from None
            if attempt == 2:
                return None
            print(f"  {err['error']}. One retry in 60 s.", flush=True)
            time.sleep(60)
            continue
        record = dict(
            **response,
            fragment_id=fid,
            phase=phase,
            started=stamp,
            prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        # Raw content is preserved verbatim. Log envelope parsing separately
        # from task validation; no extra API request is needed.
        try:
            _, record["response_json_format"] = decode_response(record)
        except (ValueError, TypeError, RecursionError) as exc:
            record["response_json_format"] = "invalid"
            record["response_json_error"] = str(exc)[:240]
        with db:
            db.execute(
                "INSERT INTO attempts(method,fid,phase,received,data) VALUES(?,?,?,1,?)",
                (*key, json.dumps(record, ensure_ascii=False, allow_nan=False)),
            )
        print(
            f"    finish={record.get('finish_reason')} tokens={record.get('output_tokens')} "
            f"json={record['response_json_format']}",
            flush=True,
        )
        return record
    raise AssertionError("unreachable")


def run_one(
    db: sqlite3.Connection, method: str, row: Record, model: str, send: Sender
) -> None | Record:
    source = method_input(row)
    if method == "B3":
        start = time.perf_counter()
        rels = extract(source)
        return {
            **prediction_record(source, rels),
            "configuration": "B3",
            "rule_version": "v2",
            "status": "ok" if rels else "empty",
            "elapsed_seconds": time.perf_counter() - start,
        }
    inv = fetch(db, method, source, "inventory", model, send)
    if inv is None:
        return None
    inventory_error = None
    try:
        inventory = checked_inventory(inv, source)
    except (ValueError, TypeError, KeyError) as exc:
        inventory_error = str(exc)
        inventory = {"works": [], "resources": [], "links": [], "rejected": [], "invalid": True}
    inventory = add_table_inventory(source, inventory)
    first = fetch(db, method, source, "primary", model, send, inventory=inventory)
    if first is None:
        return None
    initial = parse(source, first, method, inventory=inventory)
    review_base, recovered = recover_links(source, method, inventory, initial)
    second = fetch(db, method, source, "review", model, send, review_base["draft"], inventory)
    if second is None:
        return None
    reviewed = parse(source, second, method, review_base["draft"], inventory)
    selected, reply = reviewed, second
    if reviewed["status"] == "invalid_response":
        selected, reply = review_base, first
    else:
        # Preserve every accepted edge if a review edit causes it to become invalid.
        keep = {x["edge_uid"] for x in reviewed["draft"]}
        removed_ids = {
            review_base["draft"][e["id"] - 1]["edge_uid"]
            for e in reviewed["edit_audit"]
            if e["decision"] == "removed"
        }
        restored = [
            x
            for x in review_base["draft"]
            if x["edge_uid"] not in keep and x["edge_uid"] not in removed_ids
        ]
        if restored:
            # Collision or invalid edit: retain the original graph and only independently
            # validated new additions. Never let a change merge two distinct edges silently.
            audit = reviewed["edit_audit"]
            new = [x for x in reviewed["draft"] if x["edge_uid"].startswith("R")]
            selected = parse(
                source,
                {
                    "raw": json.dumps(
                        {
                            "items": [
                                x for x in review_base["draft"] if x["edge_uid"] not in removed_ids
                            ]
                            + new
                        },
                        ensure_ascii=False,
                    ),
                    "finish_reason": "stop",
                },
                method,
                inventory=inventory,
                preserve_ids=True,
            )
            selected["edit_audit"] = audit + [{"decision": "restored", "edge": x} for x in restored]
    missing = uncovered(inventory, selected["draft"])
    if (
        missing
        or inventory_error
        or any(e["decision"] == "needs_adjudication" for e in selected["edit_audit"])
        or inventory.get("rejected")
        or initial["status"] == "invalid_response"
        or reviewed["status"] == "invalid_response"
    ):
        selected["status"] = "partial" if selected["relations"] else "invalid_response"
    return {
        **reply,
        **selected,
        "inventory_error": inventory_error,
        "inventory": inventory,
        "unlinked_resources": missing,
        "inventory_recovered_links": recovered,
        "primary_status": initial["status"],
        "review_status": reviewed["status"],
        "primary_filtered": initial["filtered"],
        "primary_rejected_relations": initial["rejected_relations"],
        "review_error": reviewed.get("error_detail"),
        "selected_phase": reply["phase"],
        "configuration": method,
        "model": model,
        "backend": "lab_gateway",
    }


def export(
    db: sqlite3.Connection, method: str, out: Path, results: dict[str, Record]
) -> list[Record]:
    attempts = [
        json.loads(r[0])
        for r in db.execute("SELECT data FROM attempts WHERE method=? ORDER BY seq", (method,))
    ]
    if attempts:
        atomic(out / f"{method}.attempts.jsonl", attempts)
    atomic(out / f"{method}.jsonl", list(results.values()))
    return attempts


def score_all(
    gold: dict[str, Record], pred: dict[str, Record]
) -> tuple[dict[str, dict[str, int | float | None]], list[str]]:
    metrics, errors = evaluate(gold, pred)
    metrics["resource_only"] = resource_scores(gold, pred)
    metrics.update(extra_scores(gold, pred))
    metrics.update(semantic_scores(gold, pred))
    return metrics, errors


def report(
    db: sqlite3.Connection,
    method: str,
    out: Path,
    rows: list[Record],
    results: dict[str, Record],
    config: Record,
    attempts: list[Record],
    log: bool,
) -> Record:
    gold = {r["fragment_id"]: r for r in rows}
    metrics, errors = score_all(gold, results)
    audit = diagnostics(gold, results)
    audit.update(summary(results))
    audit["semantic_entity_link_diagnostic"] = {
        k: v for k, v in metrics.items() if k.startswith("semantic_")
    }
    if method != "B3":
        from collections import Counter

        audit["response_json_formats"] = dict(
            Counter(a.get("response_json_format", "not_received") for a in attempts)
        )
        audit["review_outcomes"] = dict(Counter(x["review_status"] for x in results.values()))
        audit["selected_phase"] = dict(Counter(x["selected_phase"] for x in results.values()))
        audit["missing_entity_or_edge_count"] = sum(
            len(x.get("unlinked_resources", [])) for x in results.values()
        )
        audit["inventory_recovered_link_count"] = sum(
            len(x.get("inventory_recovered_links", [])) for x in results.values()
        )
        audit["inventory_rejected_count"] = sum(
            len(x.get("inventory", {}).get("rejected", [])) for x in results.values()
        )
        audit["review_edits"] = dict(
            Counter(e["decision"] for x in results.values() for e in x.get("edit_audit", []))
        )
    audit["filtered_relations"] = sum(len(p.get("filtered", [])) for p in results.values())
    atomic(out / f"{method}_comparison.jsonl", list(differences(gold, results)))
    cost = {
        k: sum(r[k] for r in attempts if isinstance(r.get(k), (float, int)))
        for k in (
            "elapsed_seconds",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "total_tokens",
        )
    }
    cost["attempts"] = len(attempts)
    cost["transport_errors"] = sum(r.get("status") == "transport_error" for r in attempts)
    cost["review_attempts"] = sum(r["phase"] == "review" for r in attempts)
    if method == "B3":
        cost["elapsed_seconds"] = sum(r["elapsed_seconds"] for r in results.values())
    record = dict(
        method=method,
        commit=config["commit"],
        seed=config["seed"],
        config_path=(out / "protocol.json").as_posix(),
        metrics=metrics,
        invalid_or_failed=errors,
        diagnostics=audit,
        cost=cost,
        prediction_sha256=sha(out / f"{method}.jsonl"),
        protocol_hash=fingerprint(config),
    )
    if method != "B3":
        pred_inventory = {fid: r.get("inventory", {}) for fid, r in results.items()}
        primary = {
            r["fragment_id"]: parse(
                method_input(gold[r["fragment_id"]]),
                r,
                method,
                inventory=pred_inventory.get(r["fragment_id"], {}),
            )
            for r in attempts
            if r["phase"] == "primary" and r.get("status") != "transport_error"
        }
        record["primary_metrics"] = score_all(gold, primary)[0]
        record["primary_diagnostics"] = summary(primary)
    previous_gold = {
        r["fragment_id"]: r
        for r in read_jsonl(Path("data/annotations/dev_source_checked.jsonl"))
        if r["fragment_id"] in gold
    }
    record["v9_reference_metrics"] = score_all(previous_gold, results)[0]
    path = out / f"{method}_report.json"
    if path.exists():
        old: Record = json.loads(path.read_text(encoding="utf-8"))
        if (
            old.get("run_id")
            and old.get("prediction_sha256") == record["prediction_sha256"]
            and old.get("protocol_hash") == record["protocol_hash"]
        ):
            return old
    atomic(path, record)
    if log:
        import mlflow

        with mlflow.start_run(run_name=f"DEV120-v14-{method}") as run:
            mlflow.set_tags(
                dict(
                    stage="extraction",
                    dataset="dev_120_v10",
                    model_family=method,
                    commit=config["commit"],
                    pr=str(config["pr"]),
                    working_tree_changed=str(bool(config["working_tree_changes"])),
                )
            )
            mlflow.log_params(
                dict(
                    seed=config["seed"],
                    protocol=config["protocol"],
                    model=config["model"] if method != "B3" else "local_nlp_v2",
                    enable_thinking=False,
                    expected_rows=len(rows),
                    protocol_hash=fingerprint(config),
                )
            )
            mlflow.log_metrics(cost)
            for section, prefix in (("metrics", ""), ("primary_metrics", "primary_")):
                if section not in record:
                    continue
                mlflow.log_metrics(
                    {
                        f"{prefix}{name}_{k}": v
                        for name, group in record.get(section, {}).items()
                        for k, v in group.items()
                        if v is not None
                    }
                )
            mlflow.log_metrics({f"rows_{k}": v for k, v in audit["statuses"].items()})
            mlflow.log_metric("invalid_or_failed", len(errors))
            record["run_id"] = run.info.run_id
            atomic(path, record)
            mlflow.log_artifact(str(out / "protocol.json"))
            mlflow.log_artifact(str(path))
    return record


def execute(
    db: sqlite3.Connection,
    out: Path,
    rows: list[Record],
    config: Record,
    send: Sender,
    log: bool = True,
) -> None:
    init(db)
    for method in METHODS:
        print(f"=== {method} ===", flush=True)
        saved = out / f"{method}_report.json"
        predictions = out / f"{method}.jsonl"
        if saved.exists() and predictions.exists():
            previous = json.loads(saved.read_text(encoding="utf-8"))
            if (
                previous.get("run_id")
                and previous.get("protocol_hash") == fingerprint(config)
                and previous.get("prediction_sha256") == sha(predictions)
            ):
                print(f"{method} already complete: {previous['run_id']}", flush=True)
                continue
        results = {}
        consecutive = 0
        try:
            for i, row in enumerate(rows, 1):
                fid = row["fragment_id"]
                print(f"{method} {i}/{len(rows)} {fid}", flush=True)
                prediction = run_one(db, method, row, config["model"], send)
                if prediction is None:
                    consecutive += 1
                    print("  deferred after two transport errors", flush=True)
                    if consecutive >= 3:
                        raise PausedError(
                            "Three consecutive transport failures. Check connectivity."
                        )
                    continue
                consecutive = 0
                results[fid] = prediction
                print(
                    f"  {prediction['status']}: {len(prediction['relations'])} relations",
                    flush=True,
                )
                if prediction.get("error_detail"):
                    print("  reason:", prediction["error_detail"], flush=True)
                if i % 5 == 0:
                    current = {r["fragment_id"]: r for r in rows if r["fragment_id"] in results}
                    print("Partial Basic:", evaluate(current, results)[0]["basic"], flush=True)
                    export(db, method, out, results)
        finally:
            attempts = export(db, method, out, results)
        if len(results) != len(rows):
            print(
                f"{method}: {len(rows) - len(results)} deferred. Continuing to next method.",
                flush=True,
            )
            continue
        record = report(db, method, out, rows, results, config, attempts, log)
        print(
            method,
            record.get("run_id", "offline"),
            "F1",
            {k: v["f1"] for k, v in record["metrics"].items()},
            flush=True,
        )
    print("ALL EXPERIMENTS FINISHED", flush=True)


class Budget:
    """Bound gateway invocations including explicit transport retries per process."""

    def __init__(self, gateway: GatewayTransport, limit: int) -> None:
        self.gateway = gateway
        self.limit = limit
        self.used = 0

    def __call__(self, model: str, text: str, max_tokens: int) -> Record:
        if self.used >= self.limit:
            raise PausedError("Local call cap reached. No automatic restart.")
        self.used += 1
        print(f"    API {self.used}/{self.limit}", flush=True)
        return self.gateway(model, text, max_tokens)


def subset(rows: list[Record], pilot: bool) -> list[Record]:
    if not pilot:
        return rows
    by_id = {r["fragment_id"]: r for r in rows}
    ids = read_config(PILOT)["ids"]
    if len(set(ids)) != 20 or len(ids) != 20 or set(ids) - by_id.keys():
        raise ValueError("DEV20 pilot mismatch")
    return [by_id[f] for f in ids]


def status(out: Path) -> None:
    path = out / "state.sqlite"
    if not path.exists():
        print("No recorded attempts:", out)
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        data = db.execute("SELECT method,phase,received,data FROM attempts ORDER BY seq").fetchall()
    from collections import Counter

    print("Saved attempts:", len(data))
    print("Reported tokens:", sum((json.loads(d).get("total_tokens") or 0) for _, _, _, d in data))
    if data:
        last = json.loads(data[-1][-1])
        print(
            "Last:",
            data[-1][:2],
            last.get("error") or last.get("finish_reason"),
            "Retry-After:",
            last.get("retry_after"),
        )
    for m in METHODS:
        attempts = [(phase, ok, json.loads(d)) for method, phase, ok, d in data if method == m]
        if attempts:
            print(
                m,
                dict(
                    Counter(phase if ok else r.get("error", "failed") for phase, ok, r in attempts)
                ),
            )
        if attempts:
            print(
                m,
                "JSON envelopes:",
                dict(
                    Counter(
                        r.get("response_json_format", "not_received") for _, ok, r in attempts if ok
                    )
                ),
            )
        path = out / f"{m}_report.json"
        if path.exists():
            rep = json.loads(path.read_text(encoding="utf-8"))
            print(
                m, "Basic:", rep["metrics"]["basic"], "Strict F1:", rep["metrics"]["strict"]["f1"]
            )
            if "primary_metrics" in rep:
                print("Before review:", rep["primary_metrics"]["basic"])
        elif (out / f"{m}.jsonl").exists():
            pred = {r["fragment_id"]: r for r in read_jsonl(out / f"{m}.jsonl")}
            gold = {r["fragment_id"]: r for r in read_jsonl(SOURCE) if r["fragment_id"] in pred}
            print(m, "exported:", len(pred))
            if gold:
                metrics, _ = score_all(gold, pred)
                print(m, "Partial Basic:", metrics["basic"])
                print(
                    m,
                    "Partial F1:",
                    {
                        k: metrics[k]["f1"]
                        for k in ("basic", "strict", "resource_only", "semantic_structured")
                    },
                )
                b3_path = out / "B3.jsonl"
                if m != "B3" and b3_path.exists():
                    b3 = {
                        r["fragment_id"]: r for r in read_jsonl(b3_path) if r["fragment_id"] in gold
                    }
                    if b3.keys() == gold.keys():
                        baseline, _ = score_all(gold, b3)
                        print("B3 on same fragments:", baseline["basic"])
    print("Output:", out)
