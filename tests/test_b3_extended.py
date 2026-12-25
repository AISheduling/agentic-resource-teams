"""Regression cases for extended lexical extraction, invented text only."""

from nir_project.baseline.local_nlp import extract, extract_legacy
from nir_project.data_io import Record


def test_operation_extracts_labor_tool_and_material() -> None:
    text = "Каменщик К-1 разравнивает раствор кельмой."
    row: Record = {
        "fragment_id": "invented",
        "text": text,
        "context": "КЛАДКА ВНУТРЕННИХ КИРПИЧНЫХ СТЕН",
        "context_locators": [{"quote": "КЛАДКА ВНУТРЕННИХ КИРПИЧНЫХ СТЕН"}],
        "relations": [{"secret": "not used"}],
    }
    got = extract(row)
    assert {(r["relation"], r["resource"]["name"]) for r in got} == {
        ("requires_labor", "каменщик"),
        ("requires_equipment", "кельма"),
        ("requires_material", "кладочный раствор"),
    }
    assert all(r["work"]["name"] == "кладка внутренних кирпичных стен" for r in got)
    assert all(r["quote"] in text for r in got)
    assert extract_legacy(row) == []


def test_safety_prohibition_is_not_positive_evidence() -> None:
    assert (
        extract(
            dict(fragment_id="invented", text="Запрещается сбрасывать инструменты.", context=None)
        )
        == []
    )


def test_no_gold_dependency() -> None:
    row = dict(
        fragment_id="invented",
        text="Кладка внутренних стен. Для кладки используют подмости.",
        context=None,
    )
    assert extract(row) == extract({**row, "relations": [{"incorrect": True}]})
