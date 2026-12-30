"""Structural validation for extraction records (no model required)."""

import copy
import math
import re
from typing import Any

Record = dict[str, Any]

TYPES = {
    "requires_labor": "labor",
    "requires_equipment": "equipment",
    "requires_material": "material",
    "has_labor_norm": "norm",
}
FIELDS = {"name", "type", "grade", "count", "quantity", "unit", "per_quantity", "per_unit"}


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def string(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def positive(v: Any) -> bool:
    return type(v) in (int, float) and math.isfinite(v) and v > 0


def grade(v: Any) -> bool:
    return bool(
        (type(v) is int and v > 0)
        or (
            string(v)
            and bool(re.fullmatch(r"[1-9]\d*[–-][1-9]\d*", v))
            and int(re.split("[–-]", v)[0]) <= int(re.split("[–-]", v)[1])
        )
    )


def validate(relations: Any, text: str) -> list[Record]:
    require(isinstance(text, str), "invalid text")
    require(isinstance(relations, list), "relations must be a list")
    for r in relations:
        require(
            isinstance(r, dict) and isinstance(r.get("relation"), str) and r["relation"] in TYPES,
            "invalid relation",
        )
        w, v = r.get("work"), r.get("resource")
        require(
            isinstance(w, dict) and string(w.get("name")) and isinstance(w.get("attributes"), dict),
            "invalid work",
        )
        assert isinstance(w, dict)
        require("quantity" in w and "unit" in w, "missing work measurement")
        require(w["quantity"] is None or positive(w["quantity"]), "invalid work quantity")
        require(w["unit"] is None or string(w["unit"]), "invalid work unit")
        a = w["attributes"]
        for k in ("thickness_mm", "volume", "area", "length", "height_mm"):
            if k in a:
                require(a[k] is None or positive(a[k]), "invalid " + k)
        for k in ("reinforced", "openings"):
            if k in a:
                require(a[k] is None or type(a[k]) is bool, "invalid " + k)
        require(
            isinstance(v, dict)
            and v.keys() >= FIELDS
            and v["type"] == TYPES[r["relation"]]
            and string(v["name"]),
            "invalid resource",
        )
        assert isinstance(v, dict)
        require(v["grade"] is None or (v["type"] == "labor" and grade(v["grade"])), "invalid grade")
        require(v["count"] is None or (type(v["count"]) is int and v["count"] > 0), "invalid count")
        for k in ("quantity", "per_quantity"):
            require(v[k] is None or positive(v[k]), "invalid " + k)
        for k in ("unit", "per_unit"):
            require(v[k] is None or string(v[k]), "invalid " + k)
        require(string(r.get("quote")) and r["quote"] in text, "quote not in text")
        for k in ("conditions", "variant_id"):
            require(k in r and (r[k] is None or string(r[k])), "invalid " + k)
    return list(relations)


def validate_fragment(row: Record) -> list[Record]:
    require(isinstance(row, dict), "invalid fragment")
    for k in ("fragment_id", "doc_id", "text"):
        require(string(row.get(k)), "invalid " + k)
    require(type(row.get("page")) is int and row["page"] > 0, "invalid page")
    require(row.get("context") is None or isinstance(row["context"], str), "invalid context")
    return validate(row.get("relations"), row["text"])


def normalize_representation(relation: Record) -> Record:
    """Convert unambiguous JSON representations, never infer missing facts."""
    r = copy.deepcopy(relation)
    for container, fields in (
        (r.get("work"), ("quantity",)),
        (r.get("resource"), ("quantity", "per_quantity", "count", "grade")),
    ):
        if not isinstance(container, dict):
            continue
        for field in fields:
            value = container.get(field)
            if not isinstance(value, str):
                continue
            if field == "grade" and container.get("type") != "labor":
                continue
            if re.fullmatch(r"[1-9][0-9]*", value):
                container[field] = int(value)
            elif field in ("quantity", "per_quantity") and re.fullmatch(r"[0-9]+[.,][0-9]+", value):
                container[field] = float(value.replace(",", "."))
    return r
