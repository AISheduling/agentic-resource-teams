"""Shared normalization; no domain-dependent rules are fitted on TEST."""

import json
import unicodedata
from functools import cache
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


def name_form(value: str) -> str:
    """Orthographic normalization only: no fuzzy matching or truncation."""
    return clean(value).replace("ё", "е").replace("–", "-").replace("—", "-")


@cache
def resource_aliases(resource_type: str) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for dictionary in ("construction", "masonry"):
        for canonical, variants in (
            load_dictionary(dictionary).get("resources", {}).get(resource_type, {}).items()
        ):
            for value in [canonical, *variants]:
                key = name_form(value)
                if key in aliases and aliases[key] != name_form(canonical):
                    raise ValueError(f"ambiguous resource alias: {key}")
                aliases[key] = name_form(canonical)
    return aliases


def normalize_name(value: str, resource_type: str | None = None) -> str:
    form = name_form(value)
    if resource_type is None:
        # Keep distinct work scopes and qualifiers; no removal of modifiers.
        work_aliases = {
            "кладка кирпичных внутренних стен": "кладка внутренних кирпичных стен",
            "кладка кирпичных наружных стен": "кладка наружных кирпичных стен",
            ("укладка сборных железобетонных перемычек оконных и дверных проемов"): (
                "монтаж сборных железобетонных перемычек оконных и дверных проемов"
            ),
        }
        return work_aliases.get(form, form)
    return resource_aliases(resource_type).get(form, form)
