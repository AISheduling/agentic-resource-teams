"""Regression tests grouped by behavior."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from nir_project._engine.operation_frames import edge
from nir_project._engine.role_recovery import (
    catalog,
    equipment_measure,
    object_not_resource,
    primary_conditions,
    professional_role,
    repair,
)
from nir_project.baseline.llm_baseline import parse_prediction, run_gateway
from nir_project.baseline.local_nlp import extract, extract_legacy
from nir_project.core.normalization import normalize_name
from nir_project.data_io import Record, read_jsonl
from nir_project.evaluation.metrics import score
from nir_project.evaluation.run_evaluation import diagnostics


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


def sample() -> tuple[Record, Record]:
    row = {"fragment_id": "f1", "doc_id": "d", "page": 1, "text": "Каменщик 4 разряда."}
    rel = {
        "work": {
            "name": "кладка внутренних кирпичных стен",
            "quantity": None,
            "unit": None,
            "attributes": {},
        },
        "resource": {
            "name": "каменщик",
            "type": "labor",
            "grade": 4,
            "count": None,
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
    return row, rel


def reply(rels: list[Record]) -> Record:
    return {"raw": json.dumps({"relations": rels}, ensure_ascii=False), "finish_reason": "stop"}


def test_partial_recovery_and_representation() -> None:
    row, good = sample()
    good["resource"]["grade"] = "4"
    bad = copy.deepcopy(good)
    bad["resource"]["grade"] = "К-2"
    result = parse_prediction(row, reply([good, bad]))
    assert result["status"] == "partial"
    assert result["relations"][0]["resource"]["grade"] == 4
    assert result["rejected_relations"] == [{"index": 1, "reason": "invalid grade"}]
    assert good["resource"]["grade"] == "4"


def test_invalid_alternative_rejected_whole() -> None:
    row, good = sample()
    good["variant_id"] = "V1"
    bad = copy.deepcopy(good)
    bad["quote"] = "fake"
    assert parse_prediction(row, reply([good, bad]))["status"] == "invalid_response"


def test_normalized_metrics_keep_strict_original() -> None:
    _, good = sample()
    pred = copy.deepcopy(good)
    pred["resource"]["name"] = "каменщики"
    pred["work"]["name"] = "кладка кирпичных внутренних стен"
    assert score({"f": [good]}, {"f": [pred]}, True)["tp"] == 0
    assert score({"f": [good]}, {"f": [pred]}, True, True)["tp"] == 1
    pred["resource"]["grade"] = 5
    assert score({"f": [good]}, {"f": [pred]}, True, True)["tp"] == 0
    assert normalize_name("керамический кирпич", "material") != normalize_name("кирпич", "material")
    assert normalize_name("кладка наружных кирпичных стен") != normalize_name(
        "кладка внутренних кирпичных стен"
    )


class APIConnectionError(Exception):
    pass


class RateLimitError(Exception):
    status_code = 429


def test_transport_resume(tmp_path: Path) -> None:
    row, rel = sample()
    path = tmp_path / "pred.jsonl"
    requests = [{"fragment_id": "f1", "prompt": "source"}]

    def failing(model: str, prompt: str, max_tokens: int) -> Record:
        raise APIConnectionError()

    with pytest.raises(RuntimeError, match="APIConnectionError"):
        run_gateway([row], requests, path, "m", failing)
    assert not path.exists()
    attempts = path.with_name("pred.attempts.jsonl")
    assert read_jsonl(attempts)[0]["status"] == "transport_error"

    def ok(model: str, prompt: str, max_tokens: int) -> Record:
        return reply([rel])

    run_gateway([row], requests, path, "m", ok)
    assert read_jsonl(path)[0]["attempt"] == 2
    assert len(read_jsonl(attempts)) == 2
    run_gateway([row], requests, path, "m", ok)
    assert len(read_jsonl(attempts)) == 2


def test_rate_limit_never_retried(tmp_path: Path) -> None:
    row, _ = sample()
    n = 0

    def failing(model: str, prompt: str, max_tokens: int) -> Record:
        nonlocal n
        n += 1
        raise RateLimitError()

    with pytest.raises(RuntimeError, match="RateLimitError"):
        run_gateway(
            [row],
            [{"fragment_id": "f1", "prompt": "x"}],
            tmp_path / "rate.jsonl",
            "m",
            failing,
            retry_transient=1,
        )
    assert n == 1
    assert read_jsonl(tmp_path / "rate.attempts.jsonl")[0]["http_status"] == 429


def test_diagnostics_distinguish_partial_and_missing() -> None:
    row, rel = sample()
    row["relations"] = [rel]
    result = diagnostics({"f1": row, "f2": row}, {"f1": {"status": "partial", "relations": [rel]}})
    assert result["status_counts"] == {"partial": 1, "missing": 1}
    assert result["coverage"] == 0.5
    assert not result["complete"]


def chunk(q: str, kind: str = "prose", span: int = 1, **body: object) -> Record:
    return {"span": span, "kind": kind, "quote": q, "start": 0, "end": len(q), "content": body or q}


def raw_inventory(works: list[Record], resources: list[Record], links: list[Record]) -> Record:
    return {
        "phase": "inventory_rows_1",
        "finish_reason": "stop",
        "raw": json.dumps({"works": works, "resources": resources, "links": links}),
    }


def test_explicit_roster_recovers_different_grades_without_creating_unlinked_roles() -> None:
    q = "Плотник 5 разряда - 2 плотник 3 разряда - 1"
    row = {"text": q, "context": "Работы по возведению здания выполняет бригада:"}
    c = chunk(q)
    attempt = raw_inventory(
        [{"id": "W", "span": 1, "name": "возведение здания"}],
        [
            {"id": "R1", "span": 1, "name": "плотник 5 разряда", "type": "labor"},
            {"id": "R2", "span": 1, "name": "плотник 3 разряда", "type": "labor"},
        ],
        [{"work_id": "W", "resource_id": "R1"}, {"work_id": "W", "resource_id": "R2"}],
    )
    got = repair(row, [c], {"relations": [], "status": "partial"}, [attempt])
    assert sorted((r["resource"]["grade"], r["resource"]["count"]) for r in got["relations"]) == [
        (3, 1),
        (5, 2),
    ]
    assert not repair(row, [c], {"relations": []}, [])["relations"]


def test_transport_patient_and_permanent_installation_are_distinct() -> None:
    q = "Доставляют блоки автомобилями."
    # Source work and direct object, not the carrier.
    c = chunk(q)
    assert object_not_resource(edge("доставка блоков", "блоки", "material", q), c)
    assert not object_not_resource(edge("доставка блоков", "автомобиль", "equipment", q), c)
    q2 = "Устанавливают трубы."
    assert not object_not_resource(edge("установка труб", "трубы", "material", q2), chunk(q2))


def test_variant_rows_require_model_identity_and_disambiguating_characteristics() -> None:
    q = "17-1 Кран башенный грузоподъемностью 5 т М-10 2"
    c = chunk(
        q,
        "equipment",
        cells={
            "characteristics": "Кран башенный грузоподъемностью 5 т",
            "model": "М-10",
            "quantity": "2",
            "variant_code": "17-1",
        },
    )
    row = {"text": q, "context": "Кладка стен. Вариант оборудования."}
    p = [
        (
            "raw_inventory_link",
            {"name": "кладка стен"},
            {"name": "кран башенный грузоподъемностью 5 т", "type": "equipment"},
            1,
            None,
        )
    ]
    r = catalog(row, c, p, [c])
    assert r and r["resource"]["count"] == 2 and "М-10" in r["resource"]["name"]
    assert not catalog(row, c, [], [c])
    c2 = chunk(
        "17-2 Кран башенный грузоподъемностью 5 т М-12 1",
        "equipment",
        2,
        cells={**c["content"]["cells"], "model": "М-12", "variant_code": "17-2"},
    )
    assert not catalog(row, c, p, [c, c2])


def test_pair_measure_does_not_become_piece_count() -> None:
    q = "Рукавицы защитные пар 12"
    r = edge("монтаж", "рукавицы защитные", "equipment", q, count=12)
    c = chunk(
        q, "equipment", cells={"equipment": "Рукавицы защитные", "unit": "пар", "quantity": "12"}
    )
    equipment_measure(r, c)
    assert (
        r["resource"]["quantity"] == 12
        and r["resource"]["unit"] == "пар"
        and r["resource"]["count"] is None
    )


def test_primary_conditions_require_same_batch_and_explicit_primary_pair() -> None:
    a = raw_inventory(
        [{"id": "W", "span": 1, "name": "подача раствора"}],
        [{"id": "R", "span": 1, "name": "ящик", "type": "equipment"}],
        [],
    )
    b = {
        "phase": "primary_rows_1",
        "finish_reason": "stop",
        "raw": json.dumps(
            {
                "items": [
                    {"span": 1, "work_id": "W", "resource_id": "R", "conditions": "после осмотра"}
                ]
            }
        ),
    }
    assert len(list(primary_conditions([a, b]))) == 1
    assert not list(primary_conditions([a, {**b, "phase": "primary_rows_2"}]))
    assert not list(primary_conditions([a, {**b, "finish_reason": "length"}]))


def test_professional_scope_is_not_source_only() -> None:
    q = "Установка металлических деталей"
    c = chunk(q)
    row = {"text": q, "context": "ЕКС - Монтажник 4-го разряда Трудовые действия"}
    assert not professional_role(row, c, [])
    p = [("raw_inventory_link", {"name": q}, {"name": "монтажник", "type": "labor"}, 1, None)]
    r = professional_role(row, c, p)
    assert len(r) == 1 and r[0]["resource"]["grade"] == 4
    assert not professional_role({**row, "context": "Необходимые знания"}, c, p)


def test_gesn_untouched() -> None:
    result: Record = {"relations": []}
    assert (
        repair(
            {"text": "норма"}, [{"kind": "gesn_norm", "v195_norm": {"status": "verified"}}], result
        )
        is result
    )
