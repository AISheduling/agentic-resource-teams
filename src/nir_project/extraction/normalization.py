"""Shared normalization; no domain-dependent rules are fitted on TEST."""

import json
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def load_dictionary(name: str) -> dict[str, Any]:
    value = json.loads((ROOT / "configs/dictionaries" / f"{name}.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"dictionary {name} must be an object")
    return dict(value)


def clean(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def normalize_unit(s: str | None) -> str | None:
    if s is None:
        return None
    for canonical, aliases in load_dictionary("general")["units"].items():
        if clean(s) in {clean(x) for x in [canonical, *aliases]}:
            return str(canonical)
    return s


def parse_number(s: str) -> float:
    return float(s.replace(",", "."))


def normalize_rate(
    quantity: float | None, unit: str | None, per_quantity: float | None, per_unit: str | None
) -> tuple[float | None, str | None, float | None, str | None]:
    unit = normalize_unit(unit)
    per_unit = normalize_unit(per_unit)
    if quantity is None:
        return quantity, unit, per_quantity, per_unit
    if unit == "1000 шт":
        quantity *= 1000
        unit = "шт."
    if per_quantity is not None:
        if per_quantity <= 0:
            raise ValueError("non-positive denominator")
        quantity /= per_quantity
        per_quantity = 1
    return quantity, unit, per_quantity, per_unit
