"""DEV protocol v3: small model output, local schema construction, source-span checks."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from nir_project.baseline.gateway import json_answer
from nir_project.data_io import Record, method_input, prediction_record
from nir_project.evaluation.metrics import score
from nir_project.extraction.normalization import load_dictionary, normalize_name
from nir_project.extraction.schema import TYPES, grade, normalize_representation, validate

KIND = {v: k for k, v in TYPES.items()}
PROMPT = Path("configs/prompts/extraction_v3.txt")
DICTS = {"B0": (), "B1": ("general",), "B2": ("general", "construction", "masonry", "triggers")}


def prompt(row: Record, method: str, review: bool = False) -> str:
    source = method_input(row)
    data = {k: source[k] for k in ("text", "context", "target_norm_code") if source.get(k)}
    parts = [PROMPT.read_text(encoding="utf-8").strip()]
    if DICTS[method]:
        refs = {k: load_dictionary(k) for k in DICTS[method]}
        parts.append(
            "Словари только для интерпретации, факты бери из text. "
            + json.dumps(refs, ensure_ascii=False, separators=(",", ":"))
        )
    if review:
        parts.append(
            "Повторный разбор. Для каждого действия проверь кто его выполняет, "
            "чем, из чего и с помощью чего. Учитывай способы соединения деталей. "
            "Опирайся на текст. При отсутствии доказательств оставь список пустым. "
            "Необязательные сомнительные поля пропусти. Верни только JSON."
        )
    parts.append(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(parts)


def source_quote(text: str, quote: Any) -> str:
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("missing quote")
    if quote in text:
        return quote

    # Only whitespace and discretionary line breaks may be normalized. Recover exact bytes.
    def project(s: str) -> tuple[str, list[int]]:
        indices = []
        chars = []
        for match in re.finditer(r"\xad\s*|\s+|\S", s):
            if match[0].startswith("\xad"):
                continue
            indices.append(match.start())
            chars.append(" " if match[0].isspace() else match[0])
        return "".join(chars), indices

    hay, offsets = project(text)
    needle = project(quote.strip())[0]
    first = hay.find(needle)
    if not needle or first < 0 or hay.find(needle, first + 1) >= 0:
        raise ValueError("quote missing or ambiguous")
    return text[offsets[first] : offsets[first + len(needle) - 1] + 1]


def convert(item: Record, row: Record, changes: list[str]) -> Record:
    """Accept the compact format and genuine legacy replies for offline comparison."""
    work = item.get("work")
    resource = item.get("resource", item)
    if isinstance(resource, str):
        resource = {**item, "name": resource}
    if not isinstance(resource, dict):
        raise ValueError("invalid resource object")
    typ = resource.get("type")
    if not isinstance(typ, str) or typ not in KIND:
        raise ValueError("unknown resource type")
    if "relation" in item and item["relation"] != KIND[typ]:
        raise ValueError("relation/type conflict")
    if not isinstance(work, dict):
        work = {
            "name": work,
            "attributes": item.get("attributes", {}),
            "quantity": item.get("work_quantity"),
            "unit": item.get("work_unit"),
        }
    attrs = work.get("attributes")
    if not isinstance(attrs, dict):
        raise ValueError("invalid attributes")
    attrs = {k: v for k, v in attrs.items() if v is not None}
    q = source_quote(row["text"], item.get("quote"))
    if q != item["quote"]:
        changes.append("restored_exact_quote")
    v = {
        k: resource.get(k)
        for k in ("type", "name", "grade", "count", "quantity", "unit", "per_quantity", "per_unit")
    }
    relation = normalize_representation(
        {
            "work": {
                "name": work.get("name"),
                "attributes": attrs,
                "quantity": work.get("quantity"),
                "unit": work.get("unit"),
            },
            "relation": KIND[typ],
            "resource": v,
            "quote": q,
            "conditions": item.get("conditions"),
            "variant_id": item.get("variant_id"),
        }
    )
    v = relation["resource"]
    g = v["grade"]
    if g is not None:
        # A role code or material brand is not evidence for a grade.
        pat = (
            r"(?<![\d-])"
            + re.escape(str(g)).replace(r"\-", r"\s*[-–]\s*").replace("–", r"\s*[-–]\s*")
            + r"\s*(?:-?го\s*)?разряд"
        )
        if typ != "labor" or not grade(g) or not re.search(pat, q, re.I):
            v["grade"] = None
            changes.append("dropped_unsupported_grade")
    a = relation["work"]["attributes"]
    value = a.get("thickness_mm")
    if type(value) in (float, int):
        source = (row.get("context") or "") + " " + row["text"]
        found = re.findall(r"толщин\w*\s+(\d+(?:[.,]\d+)?)\s*(см|мм)\b", source, re.I)
        if len(found) == 1 and found[0][1].lower() == "см":
            cm = float(found[0][0].replace(",", "."))
            if cm == value:
                a["thickness_mm"] = round(cm * 10, 8)
                changes.append("thickness_cm_to_mm")
    validate([relation], row["text"])
    return relation


def parse(row: Record, reply: Record) -> Record:
    rejected: list[Record] = []
    repairs: list[Record] = []
    accepted: list[tuple[int, Record]] = []
    bad_groups: set[str] = set()
    try:
        answer = json_answer(reply)
        if "items" in answer and "relations" in answer:
            raise ValueError("ambiguous response")
        items = answer.get("items", answer.get("relations"))
        if not isinstance(items, list):
            raise ValueError("missing items array")
    except (ValueError, TypeError, KeyError, RecursionError) as e:
        return {
            **prediction_record(row, []),
            "status": "invalid_response",
            "error_detail": str(e)[:160],
            "rejected_relations": [],
            "repairs": [],
        }
    for i, item in enumerate(items):
        changes: list[str] = []
        try:
            if not isinstance(item, dict):
                raise ValueError("invalid item")
            rel = convert(item, row, changes)
            json.dumps(rel, allow_nan=False)
            accepted.append((i, rel))
            if changes:
                repairs.append({"index": i, "changes": changes})
        except (ValueError, TypeError, KeyError, OverflowError) as e:
            rejected.append({"index": i, "reason": str(e)[:160]})
            if isinstance(item, dict) and isinstance(item.get("variant_id"), str):
                bad_groups.add(item["variant_id"])
    kept = []
    for i, rel in accepted:
        if rel["variant_id"] in bad_groups:
            rejected.append({"index": i, "reason": "incomplete alternative"})
        else:
            kept.append(rel)
    status = ("partial" if kept else "invalid_response") if rejected else "ok" if kept else "empty"
    return {
        **prediction_record(row, kept),
        "status": status,
        "rejected_relations": rejected,
        "repairs": repairs,
    }


def resource_scores(gold: dict[str, Record], pred: dict[str, Record]) -> Record:
    """Unique (type, normalized name) within a fragment. Not an edge score."""

    def names(r: Record) -> list[Record]:
        pairs = {
            (rel["relation"], normalize_name(rel["resource"]["name"], rel["resource"]["type"]))
            for rel in r["relations"]
        }
        return [
            {"work": {"name": "*"}, "relation": kind, "resource": {"name": name}}
            for kind, name in pairs
        ]

    expected = {fid: names(row) for fid, row in gold.items()}
    actual = {
        fid: names(row)
        for fid, row in pred.items()
        if not row.get("error") and row.get("status") != "invalid_response"
    }
    return dict(score(expected, actual))


def summary(pred: dict[str, Record]) -> Record:
    return {
        "statuses": dict(Counter(r["status"] for r in pred.values())),
        "repairs": dict(
            Counter(c for r in pred.values() for op in r.get("repairs", []) for c in op["changes"])
        ),
        "rejected": dict(
            Counter(a["reason"] for r in pred.values() for a in r.get("rejected_relations", []))
        ),
    }
