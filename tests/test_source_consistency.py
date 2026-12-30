"""Source-only regression tests: do not use gold as a source of facts."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from nir_project._engine.operation_frames import edge
from nir_project._engine.source_consistency import (
    compatible_values,
    identity,
    measure_fix,
    merge_fields,
    repair,
)
from nir_project._engine.source_rows import (
    enrich,
    header_bridge,
    outer_maps,
    source_pages,
    source_row,
    volume_maps,
)
from nir_project.data_io import Record, method_input
from nir_project.extraction import configure
from nir_project.pipeline import load_split, read_predictions


def physical(doc: str, page: int, start: int) -> Record:
    raw = next(r for r in source_pages()[f"{doc}:{page}"]["rows"] if r["start"] == start)
    row = {"text_locator": {"doc_id": doc, "page": page, "start": start, "end": raw["end"]}}
    return source_row(row, {"start": 0, "end": raw["end"] - start, "table_id": raw["table_id"]})


def test_split_header_is_context_not_data() -> None:
    bridge = header_bridge("SRC.TK_INNER_380", 20, 2191)
    assert bridge and bridge["context_only"]
    assert bridge["continued_header_cells"][0]["page"] == 21
    assert "тчик" in bridge["continued_header_cells"][0]["text"]
    assert header_bridge("SRC.TK_INNER_380", 21, 29) == bridge
    row = physical("SRC.TK_INNER_380", 21, 41)
    assert row["cells"]["quantity"]["text"] == "1"
    assert row["cells"]["model"]["text"] == "СО-126"
    assert row["header"]["adjacent_page_proof"] == bridge
    previous = physical("SRC.TK_INNER_380", 21, 857)
    assert previous["following_page_model_context"]["text"] == "ГОСТ 11042-90"


def test_collapsed_row_restores_physical_columns() -> None:
    row = physical("SRC.TK_INNER_380", 22, 14)
    assert row["kind"] == "equipment"
    assert row["cells"]["equipment"]["text"] == "Лопата растворная"
    assert row["cells"]["quantity"]["text"] == "1"
    assert "Примечание" not in row["cells"]["quantity"]["text"]


def test_cross_page_work_volume_grid_and_reset() -> None:
    doc = "SRC.TTK_WALLS"
    maps = volume_maps(doc)
    assert maps[(5, 118)][0] == "work_volume"
    assert maps[(5, 118)][3] == 4
    assert maps[(7, 22)][3] == 6
    assert maps[(8, 127)][3] == 7
    assert maps[(9, 225)][3] == 7
    assert (46, 79) not in maps
    row = physical(doc, 7, 22)
    assert row["cells"]["unit"]["text"] == "1000 шт."
    assert row["cells"]["work_quantity"]["text"] == "45,803"
    assert row["continuation"]
    assert row["continuation"]["canonical"].startswith("подача")


def test_work_basis_not_total_and_norm_total_unchanged() -> None:
    chunk: Record = {
        "kind": "labor_norm",
        "content": {
            "cells": {"unit": "100 т", "operation": "Подача блоков", "work_quantity": "5,57"}
        },
    }
    rel: Record = {
        "work": {"name": "подача блоков", "quantity": 5.57, "unit": "т"},
        "resource": {"type": "equipment"},
    }
    measure_fix({}, chunk, rel)
    assert rel["work"]["quantity"] == 100
    assert rel["work"]["unit"] == "т"
    assert rel["work"]["source_work_volume"]["value"] == 5.57
    rel["resource"]["type"] = "norm"
    before = copy.deepcopy(rel)
    measure_fix({}, chunk, rel)
    assert rel == before
    chunk["content"]["incomplete_columns"] = ["unit"]
    rel["resource"]["type"] = "equipment"
    before = copy.deepcopy(rel)
    measure_fix({}, chunk, rel)
    assert rel == before


def test_dedup_never_merges_distinct_rows_or_conflicting_attributes() -> None:
    a: Record = {
        "work": {"name": "кладка стен", "attributes": {}},
        "resource": {"name": "каменщик", "type": "labor", "grade": 3},
        "relation": "requires",
        "quote": "каменщик",
    }
    b = copy.deepcopy(a)
    c = {"source_structure": {"table_id": "test", "start": 1}}
    d = {"source_structure": {"table_id": "test", "start": 2}}
    assert identity(a, c) != identity(b, d)
    b["resource"]["grade"] = 4
    assert identity(a, c) != identity(b, c)
    assert not compatible_values(a, b)
    b["resource"]["grade"] = 3
    a["resource"]["count"] = 1
    b["resource"]["count"] = 2
    assert not compatible_values(a, b)
    a["resource"]["count"] = None
    assert compatible_values(a, b)
    merge_fields(a, b)
    assert a["resource"]["count"] == 2


@pytest.mark.parametrize("status", ["completed", "partial"])
def test_repair_keeps_source_quote_and_status(status: str) -> None:
    """Exercise repair and repeated application even without historical replies."""
    from nir_project.core.pdf_layout import pages

    doc = "SRC.LABOR_7353"
    quote = "Каменщик К-2 лопатой разравнивает грядку раствора для образования постели"
    start = pages()[doc, 19].index(quote)
    source: Record = {
        "doc_id": doc,
        "page": 19,
        "text": quote,
        "text_locator": {"doc_id": doc, "page": 19, "start": start, "end": start + len(quote)},
    }
    chunk = {"kind": "prose", "quote": quote, "start": 0, "end": len(quote)}
    relation = edge("разравнивание раствора", "лопата", "equipment", quote)
    before: Record = {"execution_status": status, "relations": [relation]}
    original = copy.deepcopy(before)
    after = repair(source, [chunk], before)
    assert before == original
    assert after["execution_status"] == status
    assert any(
        r["quote"] == quote and r["resource"]["name"] == "лопата" for r in after["relations"]
    )
    assert all(r["quote"] in source["text"] for r in after["relations"])
    assert repair(source, [chunk], after)["relations"] == after["relations"]


@pytest.mark.parametrize("dataset", ["DEV120"])
def test_offline_pass_preserves_frozen_quotes_and_execution_status(
    dataset: str, archive_dir: Path
) -> None:
    v, _ = configure()
    _, rows = load_split(dataset)
    path = archive_dir / "B2.jsonl"
    pred = read_predictions(path)
    assert set(pred) == {row["fragment_id"] for row in rows}, f"Incomplete archive: {path}"
    for row in rows:
        source = method_input(row)
        before = pred[row["fragment_id"]]
        chunks = enrich(source, v.segments(source))
        after = repair(source, chunks, before)
        assert before["execution_status"] == after["execution_status"]
        assert all(r["quote"] in source["text"] for r in after["relations"])
        recovered = {
            r["quote"]
            for r in after["relations"]
            if r.get("source_material_recovery") or r.get("source_method_branch")
        }
        assert {r["quote"] for r in after["relations"]} <= {
            r["quote"] for r in before["relations"]
        } | recovered
        assert repair(source, chunks, after)["relations"] == after["relations"]


def test_outer_variant_quantities_and_project_statement() -> None:
    r = physical("SRC.TK_OUTER_3", 12, 190)
    assert r["kind"] == "equipment_variants"
    assert r["cells"]["quantity_I"]["text"] == "1"
    assert "quantity_II" not in r["cells"]
    assert "quantity" not in r["cells"]
    r = physical("SRC.TK_OUTER_3", 13, 956)
    assert r["kind"] == "material_statement"
    assert r["cells"]["project_work_volume"]["text"] == "265"
    assert r["cells"]["consumption_rate"]["text"] == "0,392 тыс. шт."
    assert r["cells"]["project_total"]["text"] == "104"
    assert outer_maps()[(13, 104)][0] == "continuation"


def test_outer_quality_period_and_tolerances_are_distinct() -> None:
    r = physical("SRC.TK_OUTER_3", 4, 533)
    assert r["cells"]["period"]["text"] == "После выполнения каждых 10 м3 кладки"
    assert "15 мм" in r["cells"]["tolerance"]["text"]
    assert r["cells"]["performers"]["text"] == "Мастер"


def test_outer_rows_reach_model_without_cross_variant_quantity() -> None:
    from nir_project._engine.source_rows import model_context
    from nir_project.core.pdf_layout import pages

    doc, page = "SRC.TK_OUTER_3", 12
    a, b = 190, 345
    text = pages()[(doc, page)][a:b]
    row = {
        "doc_id": doc,
        "page": page,
        "text": text,
        "text_locator": {"doc_id": doc, "page": page, "start": a, "end": b},
    }
    chunks = model_context(
        row,
        [
            {
                "span": 1,
                "kind": "prose",
                "start": 0,
                "end": len(text),
                "quote": text,
                "content": text,
            }
        ],
    )
    assert len(chunks) == 2
    assert all(c["kind"] == "equipment" for c in chunks)
    assert all(c["quote"] == text[c["start"] : c["end"]] for c in chunks)
    assert all("quantity" not in c["content"]["cells"] for c in chunks)
    assert chunks[0]["content"]["cells"]["quantity_I"] == "1"
    assert chunks[1]["content"]["cells"]["quantity_I"] == "1"
