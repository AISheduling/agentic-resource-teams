"""Regression tests grouped by behavior."""

import json
from pathlib import Path

import pytest
import yaml

from nir_project.baseline.llm_baseline import prepare
from nir_project.baseline.local_nlp import extract
from nir_project.core.normalization import normalize_rate, normalize_unit, parse_number
from nir_project.core.prepare_dataset import prepare_row
from nir_project.data_io import method_input
from nir_project.retrieval.corpus import Page

ROOT = Path(__file__).resolve().parents[1]


def test_units() -> None:
    assert normalize_unit("куб. м") == "м³"
    assert normalize_rate(121, "чел-ч", 100, "м2") == (1.21, "чел.-ч", 1, "м²")
    assert normalize_rate(0.38, "тыс. шт.", 1, "м3") == (380, "шт.", 1, "м³")
    assert parse_number("2,86") == 2.86


def test_registry() -> None:
    sources = yaml.safe_load((ROOT / "data/sources_rw.yaml").read_text(encoding="utf-8"))
    ids = [s["id"] for s in sources["sources"]]
    mapping = json.loads((ROOT / "configs/corpus_map.json").read_text(encoding="utf-8"))
    assert len(set(ids)) == len(ids)
    assert set(mapping) <= set(ids)


def test_source_context_and_no_gold_leak() -> None:
    page = Page(
        "SRC.LABOR_7353",
        1,
        "Кладка внутренних стен 1 Назначение Исполнитель: каменщик 4 разряда — 1 чел.",
    )
    row = prepare_row(
        dict(
            fragment_id="synthetic",
            doc_id=page.doc_id,
            page=1,
            text="Исполнитель: каменщик 4 разряда — 1 чел.",
            context="MANUAL_LEAK",
            relations=[{"secret": "GOLD_LEAK"}],
        ),
        [page],
    )
    assert row["context"] == "Кладка внутренних стен"
    assert row["context_locators"][0]["quote"] == row["context"]
    assert row["text_locator"]["quote"] == row["text"]
    assert "relations" not in method_input(row)
    for config in ("B0", "B1", "B2"):
        request = prepare([row], config)[0]["prompt"]
        assert "MANUAL_LEAK" not in request
        assert "GOLD_LEAK" not in request
    assert extract(row)[0]["resource"]["grade"] == 4


def test_unlocated_context_rejected() -> None:
    with pytest.raises(ValueError, match="unlocated context"):
        method_input(dict(fragment_id="synthetic", text="Example", context="manual"))


def test_equipment_is_not_bound_across_operations() -> None:
    # Invented text, not a reproduction of a normative document.
    row = dict(
        fragment_id="synthetic",
        context=None,
        text="Кладка наружных стен толщиной 770 мм. Для монтажа перемычек применяют кран.",
    )
    assert extract(row) == []


def test_equipment_quote_is_local() -> None:
    row = dict(
        fragment_id="synthetic",
        context=None,
        text="Кладка внутренних стен. Для кладки используют подмости. Другая информация.",
    )
    result = extract(row)
    assert result
    assert result[0]["quote"] == "Для кладки используют подмости."
