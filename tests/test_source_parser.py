"""Regression tests grouped by behavior."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pytest

from nir_project._engine import norm_geometry
from nir_project._engine.norm_details import declaration as final_declaration
from nir_project._engine.norm_details import norm_details as final_norm_details
from nir_project._engine.norm_geometry import (
    b3_quality,
    declaration,
    finalise,
    norm_relation,
    norm_supported,
    segments,
)
from nir_project._engine.source_geometry import activate, base, norm_relations, quality_period
from nir_project.core import pdf_layout as layout
from nir_project.core.schema import validate_fragment
from nir_project.data_io import Record, method_input


def example() -> tuple[Record, Record]:
    row = {"text": "Машина 2,5 9,0"}
    seg = {
        "kind": "gesn_norm",
        "quote": row["text"],
        "content": {
            "cells": {
                "resource_code": "91.05.01-017",
                "resource_name": "Машина",
                "unit": "маш.-ч",
                "norm_08-02-001-01": "2,5",
                "norm_08-02-001-02": "9,0",
            },
            "norm_selection": {
                "code": "08-02-001-01",
                "title": "Установка конструкций",
                "variant": "до 4 м",
                "base": "100 м2",
                "value": "2,5",
                "header_locator": {"page": 1, "start": 5, "end": 11},
                "status": "verified_column",
            },
        },
    }
    return row, seg


def test_column_and_denominator() -> None:
    row, seg = example()
    r = norm_relations(row, [seg])[0]
    assert r["resource"]["quantity"] == 2.5
    assert r["resource"]["per_quantity"] == 100
    assert r["resource"]["per_unit"] == "м²"
    assert r["work"]["quantity"] is None
    assert r["resource"]["count"] is None
    assert r["resource"]["type"] == "equipment"


def test_no_guessing() -> None:
    row, s = example()
    for val in ("-", "", None, "0"):
        s["content"]["norm_selection"]["value"] = val
        assert not norm_relations(row, [s])
    s["content"]["norm_selection"]["value"] = "П"
    assert norm_relations(row, [s])[0]["resource"]["quantity"] is None
    s["content"]["norm_selection"]["status"] = "unresolved_column"
    assert not norm_relations(row, [s])
    assert base("т (нормы 01), 100 м2 (нормы 02)") == (None, None)


def test_quality_period_same_actor_only() -> None:
    row = {"text": "Проверка отметок. Геодезист. До монтажа."}
    c = {
        "kind": "quality_control",
        "quote": row["text"],
        "content": {
            "cells": {
                "operation": "Монтаж",
                "parameter": "Отметки",
                "performers": "Геодезист",
                "period": "До монтажа",
            }
        },
    }
    r: Record = {
        "work": {"name": "проверка отметок", "attributes": {}, "quantity": None, "unit": None},
        "resource": {
            "name": "Геодезист",
            "type": "labor",
            "count": None,
            "grade": None,
            "quantity": None,
            "unit": None,
            "per_quantity": None,
            "per_unit": None,
        },
        "relation": "requires_labor",
        "quote": row["text"],
        "conditions": None,
        "variant_id": None,
    }
    assert (
        quality_period(row, {"relations": [r]}, [c])["relations"][0]["conditions"] == "До монтажа"
    )
    r["resource"]["name"] = "Мастер"
    assert quality_period(row, {"relations": [r]}, [c])["relations"][0]["conditions"] is None


def test_original_snapshot_pages_unchanged() -> None:
    old = json.loads(Path("data/prepared/text_layout.json").read_text(encoding="utf-8"))
    new = json.loads(Path("data/prepared/pdf_layout.json").read_text(encoding="utf-8"))
    assert all(new["pages"][k] == v for k, v in old["pages"].items())


def test_dev_segments_unchanged() -> None:
    from nir_project._engine.operation_scope import scoped_segments
    from nir_project._engine.source_geometry import enrich
    from nir_project.data_io import read_jsonl

    src = [method_input(r) for r in read_jsonl(Path("data/prepared/dev120.jsonl"))]
    assert len(src) == 120
    original = layout.SNAPSHOT
    try:
        before = [scoped_segments(r) for r in src]
        activate()
        after = [enrich(r, scoped_segments(r)) for r in src]
        assert before == after
    finally:
        layout.SNAPSHOT = original
        layout.snapshot.cache_clear()


def test_pdf_coverage_and_real_geometry() -> None:
    from nir_project._engine.source_checks import verify
    from nir_project._engine.source_geometry import enrich

    original = layout.SNAPSHOT
    try:
        assert verify(require_pdf=True)
        for k, page in layout.snapshot()["pages"].items():
            if not k.startswith("SRC.GESN"):
                continue
            doc, pg = k.split(":")
            pg = int(pg)
            for raw in page["rows"]:
                for key in raw.get("norm_headers", {}):
                    code = key[5:]
                    if not raw.get("norm_variants", {}).get(code):
                        continue
                    text = layout.pages()[doc, pg][raw["start"] : raw["end"]]
                    row = {
                        "fragment_id": "source-fixture",
                        "doc_id": doc,
                        "page": pg,
                        "text": text,
                        "target_norm_code": code,
                        "text_locator": {
                            "doc_id": doc,
                            "page": pg,
                            "start": raw["start"],
                            "end": raw["end"],
                            "offset_basis": "flat",
                        },
                    }
                    chunks = enrich(row, layout.segments(row))
                    rels = norm_relations(row, chunks)
                    if rels:
                        assert rels[0]["quote"] in text
                        assert rels[0]["norm_source"]["code"] == code
                        return
        raise AssertionError("No complete source fixture")
    finally:
        layout.SNAPSHOT = original
        layout.snapshot.cache_clear()


def test_quality_object_not_material() -> None:
    row = {"text": "Контроль кирпича. Внешний осмотр."}
    c = {
        "kind": "quality_control",
        "quote": row["text"],
        "content": {
            "cells": {
                "operation": "Кладка",
                "parameter": "кирпич",
                "method_and_tools": "Внешний осмотр",
            }
        },
    }
    r: Record = {
        "work": {"name": "контроль кирпича", "attributes": {}, "quantity": None, "unit": None},
        "resource": {
            "name": "кирпич",
            "type": "material",
            "count": None,
            "grade": None,
            "quantity": None,
            "unit": None,
            "per_quantity": None,
            "per_unit": None,
        },
        "relation": "requires_material",
        "quote": row["text"],
        "conditions": None,
        "variant_id": None,
    }
    result = quality_period(row, {"relations": [r]}, [c])
    assert result["relations"] == [] and result["status"] == "partial"
    r["work"]["name"] = "кладка"
    assert quality_period(row, {"relations": [r]}, [c])["relations"] == [r]


DOC = "SOURCE.synthetic"
CODE = "99-01-123-02"


class RowFactory(Protocol):
    def __call__(
        self,
        resource: str = "Вода",
        unit: str = "м3",
        code: str = "01.7.03.01-0001",
        value: str = "1,4",
        target: str | None = CODE,
        base: str = "10 м2",
        first: str = "0,7",
    ) -> tuple[Record, Record]: ...


@pytest.fixture
def make_row(monkeypatch: pytest.MonkeyPatch) -> Iterator[RowFactory]:
    def make(
        resource: str = "Вода",
        unit: str = "м3",
        code: str = "01.7.03.01-0001",
        value: str = "1,4",
        target: str | None = CODE,
        base: str = "10 м2",
        first: str = "0,7",
    ) -> tuple[Record, Record]:
        head = (
            "Таблица ГЭСН 99-01-123 Кладка стен из кирпича "
            f"Состав работ: 01. Кладка из кирпича. Измеритель: {base} "
            "Кладка стен кирпичных наружных: "
            "99-01-123-01 при высоте этажа до 3 м "
            "99-01-123-02 при высоте этажа свыше 3 м "
            "Код ресурса Наименование элемента затрат Ед. изм. 123-01 123-02 "
        )
        line = " ".join(x for x in (code, resource, unit, first, value) if x)
        page = head + line
        a = len(head)
        starts = []
        cursor = a
        cells = []
        for col, val in (
            ("resource_code", code),
            ("resource_name", resource),
            ("unit", unit),
            ("norm_99-01-123-01", first),
            ("norm_99-01-123-02", value),
        ):
            words = []
            for word in val.split():
                start = page.index(word, cursor)
                cursor = start + len(word)
                words.append({"start": start, "end": cursor, "text": word, "bbox": [0, 0, 1, 1]})
            if words:
                starts.append(words[0]["start"])
                cells.append({"column": col, "words": words, "bbox": [0, 0, 1, 1]})
        headers = {}
        for suffix in ("01", "02"):
            short = "123-" + suffix
            start = head.rindex(short)
            headers["norm_99-01-123-" + suffix] = {"page": 1, "start": start, "end": start + 6}
        raw = {
            "kind": "gesn_norm",
            "start": a,
            "end": len(page),
            "table_id": DOC + ":99-01-123",
            "cells": cells,
            "norm_headers": headers,
            "norm_title": "Кладка стен из кирпича",
            "norm_variants": {
                "99-01-123-01": "при высоте этажа до 3 м",
                CODE: "при высоте этажа свыше 3 м",
            },
            "norm_base": base,
        }
        snap = {
            "pages": {
                DOC + ":1": {"sha256": hashlib.sha256(page.encode()).hexdigest(), "rows": [raw]}
            }
        }
        monkeypatch.setattr(layout, "pages", lambda: {(DOC, 1): page})
        monkeypatch.setattr(layout, "snapshot", lambda: snap)
        declaration.cache_clear()
        pos = a + len(code) + 1 if code else a
        text = page[pos:]
        return {
            "fragment_id": "synthetic",
            "doc_id": DOC,
            "page": 1,
            "text": text,
            "context": "",
            "context_locators": [],
            "target_norm_code": target,
            "text_locator": {
                "doc_id": DOC,
                "page": 1,
                "start": pos,
                "end": len(page),
                "offset_basis": "flat",
                "quote": text,
            },
        }, raw

    yield make
    declaration.cache_clear()


def chunk(row: Record) -> Record:
    return segments(row, layout.segments)[0]


def test_code_outside_span_and_selected_column(make_row: RowFactory) -> None:
    row, _ = make_row()
    c = chunk(row)
    d = c["v195_norm"]
    assert d["status"] == "verified"
    assert d["resource_code_locator"]["end"] <= row["text_locator"]["start"]
    assert d["quantity"] == 1.4
    r = norm_relation(c)
    assert r is not None
    assert r["resource"]["quantity"] == 1.4
    assert r["resource"]["per_quantity"] == 10
    assert r["work"]["attributes"] == {"norm_code": CODE}
    assert r["work"]["quantity"] == 10
    assert r["work"]["unit"] == "м²"
    validate_fragment(dict(row, relations=[r]))


@pytest.mark.xfail(
    strict=True,
    reason="Existing source title word-order mismatch; retained for regression tracking",
)
def test_source_title_word_order(make_row: RowFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise the final installed norm parser even in an isolated test run.
    # Otherwise this regression depends on whether another test assembled the engine.
    monkeypatch.setattr(norm_geometry, "norm_details", final_norm_details)
    final_declaration.cache_clear()
    try:
        row, _ = make_row()
        assert chunk(row)["v195_norm"]["work_name"] == "кладка наружных кирпичных стен"
    finally:
        final_declaration.cache_clear()


def test_optional_code_labor_not_grade_or_count(make_row: RowFactory) -> None:
    row, _ = make_row(resource="Средний разряд работы 3,2", unit="чел.-ч", code="")
    c = chunk(row)
    r = norm_relation(c)
    assert r is not None
    assert r["resource"]["type"] == "norm"
    assert r["resource"]["grade"] is None and r["resource"]["count"] is None
    assert r["resource"]["average_grade"] == 3.2
    assert r["norm_source"]["resource_code"] is None


def test_optional_code_machine_and_untyped_material(make_row: RowFactory) -> None:
    row, _ = make_row(resource="Краны башенные", unit="маш.-ч", code="")
    r = norm_relation(chunk(row))
    assert r is not None and r["resource"]["type"] == "equipment"
    row, _ = make_row(code="")
    assert chunk(row)["v195_norm"]["status"] == "unresolved_resource_type"


@pytest.mark.parametrize("value", ["", "-", "—"])
def test_empty_column_is_not_assertion(make_row: RowFactory, value: str) -> None:
    row, _ = make_row(value=value)
    c = chunk(row)
    assert c["v195_norm"]["status"] == "blank_selected"
    assert norm_relation(c) is None


def test_project_quantity_not_zero(make_row: RowFactory) -> None:
    row, _ = make_row(value="П")
    r = norm_relation(chunk(row))
    assert r is not None
    assert r["resource"]["quantity"] is None
    assert r["resource"]["unit"] == "м³"


@pytest.mark.parametrize("target", [None, "99-01-999-02", "99-01-123-03"])
def test_unresolved_norm_never_guesses(make_row: RowFactory, target: str) -> None:
    row, _ = make_row(target=target)
    c = chunk(row)
    assert c["v195_norm"]["status"] != "verified"
    assert norm_relation(c) is None


def test_wrong_header_and_stale_variant_blocked(make_row: RowFactory) -> None:
    row, raw = make_row()
    raw["norm_headers"]["norm_" + CODE]["start"] -= 1
    assert norm_relation(chunk(row)) is None
    row, raw = make_row()
    raw["norm_variants"][CODE] = "при высоте этажа до 99 м"
    assert chunk(row)["v195_norm"]["status"] == "unresolved_work"


def test_multibase_explicit_range(make_row: RowFactory) -> None:
    # The different base belongs to a different selected code.
    row, _ = make_row(base="т (норма 99-01-123-01); 100 м2 (норма 99-01-123-02)")
    r = norm_relation(chunk(row))
    assert r is not None
    assert r["resource"]["per_quantity"] == 100
    assert r["resource"]["per_unit"] == "м²"


def test_model_repair_not_fallback(make_row: RowFactory) -> None:
    row, _ = make_row()
    c = chunk(row)
    candidate = norm_relation(c)
    assert candidate is not None
    candidate["resource"]["quantity"] = 0.7
    for m in ("B0", "B1", "B2"):
        result = finalise(row, [c], {"relations": [candidate], "status": "ok"}, m)
        assert result["relations"][0]["resource"]["quantity"] == 1.4
        empty = finalise(row, [c], {"relations": [], "status": "empty"}, m)
        assert empty["relations"] == [] and empty["status"] == "partial"
        invalid = finalise(row, [c], {"relations": [], "status": "invalid_response"}, m)
        assert invalid["status"] == "invalid_response"
        wrong = norm_relation(c)
        assert wrong is not None
        wrong["resource"]["name"] = "воображаемый материал"
        assert not finalise(row, [c], {"relations": [wrong], "status": "ok"}, m)["relations"]
    assert finalise(row, [c], {"relations": [], "status": "empty"}, "B3")["relations"]
    assert not norm_supported({"name": "вода", "mention": "несуществующая цитата"}, "material", c)


def test_quality_resources_not_inspected_object() -> None:
    text = "Кирпичная кладка Толщина стен Рулетка Мастер После каждого этажа"
    row = {"text": text, "context": ""}
    c = {
        "kind": "quality_control",
        "quote": text,
        "content": {
            "cells": {
                "operation": "Кирпичная кладка",
                "parameter": "Толщина стен",
                "method_and_tools": "Рулетка",
                "performers": "Мастер",
                "period": "После каждого этажа",
            }
        },
    }
    rs = b3_quality(row, c)
    assert {r["resource"]["name"] for r in rs} == {"рулетка", "мастер"}
    assert all(r["conditions"] == "После каждого этажа" for r in rs)
