"""Micro scores. Alternative labels are local, not semantic identifiers."""

from collections import Counter
from decimal import Decimal
from typing import Any

from nir_project.extraction.normalization import clean, normalize_name, normalize_unit
from nir_project.extraction.schema import Record


def freeze(value: Any) -> Any:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (float, int)):
        return ("number", Decimal(str(value)).normalize())
    if isinstance(value, dict):
        return tuple(sorted((k, freeze(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


def key(r: Record, strict: bool = False, normalized: bool = False) -> tuple[Any, ...]:
    w, v = r["work"], r["resource"]
    basic = (clean(w["name"]), r["relation"], clean(v["name"]))
    if normalized:
        basic = (normalize_name(w["name"]), r["relation"], normalize_name(v["name"], v["type"]))
    if not strict:
        return basic
    return basic + (
        freeze(
            [
                w["quantity"],
                normalize_unit(w["unit"]),
                w["attributes"],
                {
                    x: normalize_unit(v[x]) if x in ("unit", "per_unit") else v[x]
                    for x in ("grade", "count", "quantity", "unit", "per_quantity", "per_unit")
                },
                r["conditions"],
            ]
        ),
    )


def _units(rows: list[Record], strict: bool, normalized: bool = False) -> Counter[Any]:
    # Each ungrouped relation is a singleton. A named alternative is a multiset
    # of member relations; the entire group must match regardless of label.
    groups: dict[str, list[tuple[Any, ...]]] = {}
    result: Counter[Any] = Counter()
    for row in rows:
        k = key(row, strict, normalized)
        label = row.get("variant_id") if strict else None
        if label is None:
            result[("single", k)] += 1
        else:
            groups.setdefault(label, []).append(k)
    for members in groups.values():
        result[("group", frozenset(Counter(members).items()))] += 1
    return result


def _weight(unit: tuple[Any, ...]) -> int:
    return sum(n for _, n in unit[1]) if unit[0] == "group" else 1


def score(
    gold: dict[str, list[Record]],
    pred: dict[str, list[Record]],
    strict: bool = False,
    normalized: bool = False,
) -> dict[str, int | float | None]:
    tp = fp = fn = 0
    for fid in gold.keys() | pred.keys():
        g = _units(gold.get(fid, []), strict, normalized)
        p = _units(pred.get(fid, []), strict, normalized)
        tp += sum(_weight(k) * n for k, n in (g & p).items())
        fp += sum(_weight(k) * n for k, n in (p - g).items())
        fn += sum(_weight(k) * n for k, n in (g - p).items())
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    )
