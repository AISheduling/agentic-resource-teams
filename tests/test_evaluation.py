"""Regression tests grouped by behavior."""

import copy

import pytest

from nir_project.core.schema import validate_fragment
from nir_project.data_io import Record
from nir_project.evaluation.metrics import score
from nir_project.evaluation.run_evaluation import evaluate


def example() -> Record:
    return dict(
        fragment_id="example",
        doc_id="synthetic",
        page=1,
        context=None,
        text="Кладка стен, каменщик 4 разряда.",
        relations=[
            dict(
                work=dict(
                    name="кладка стен", quantity=None, unit=None, attributes={"thickness_mm": 380}
                ),
                relation="requires_labor",
                resource=dict(
                    name="каменщик",
                    type="labor",
                    grade=4,
                    count=1,
                    quantity=None,
                    unit=None,
                    per_quantity=None,
                    per_unit=None,
                ),
                quote="каменщик 4 разряда",
                conditions=None,
                variant_id=None,
            )
        ],
    )


def test_gold_valid() -> None:
    validate_fragment(example())


def test_negative_count() -> None:
    row = example()
    row["relations"][0]["resource"]["count"] = -1
    with pytest.raises(ValueError):
        validate_fragment(row)


def test_invalid_quote() -> None:
    row = example()
    row["relations"][0]["quote"] = "NONEXISTENT"
    with pytest.raises(ValueError):
        validate_fragment(row)


def test_invalid_resource_type() -> None:
    row = example()
    row["relations"][0]["resource"] = None
    with pytest.raises(ValueError):
        validate_fragment(row)


def test_strict_numeric_equality() -> None:
    row = example()["relations"]
    predicted = copy.deepcopy(row)
    predicted[0]["work"]["attributes"]["thickness_mm"] = 380.0
    assert score({"id": row}, {"id": predicted}, True)["f1"] == 1.0


def test_missing_prediction() -> None:
    metrics, errors = evaluate({"example": example()}, {})
    assert metrics["strict"]["fn"] == 1
    assert errors == ["example"]


def test_grouping_not_label_presence() -> None:
    a = example()["relations"][0]
    b = copy.deepcopy(a)
    b["resource"]["grade"] = 2
    a["variant_id"] = b["variant_id"] = "A"
    pred = copy.deepcopy([a, b])
    pred[0]["variant_id"] = pred[1]["variant_id"] = "Different"
    assert score({"x": [a, b]}, {"x": pred}, True)["f1"] == 1.0
    pred[1]["variant_id"] = "Separate"
    assert score({"x": [a, b]}, {"x": pred}, True)["f1"] == 0.0
    assert score({"x": [a, b]}, {"x": pred}, False)["f1"] == 1.0
