import pytest

from nir_project.retrieval.metrics import aggregate, evaluate_query


def test_partial_is_not_precision() -> None:
    result = evaluate_query(["x", "a"], {"a", "b"}, "partial", 2)
    assert result["known_recall"] == 0.5
    assert result["known_mrr"] == 0.5
    assert result["known_precision_lower_bound"] == 0.5
    assert "precision" not in result


def test_complete_and_no_answer() -> None:
    trace = [
        dict(found=["a"], relevant=["a"], judgment="complete"),
        dict(found=["x"], relevant=[], judgment="no_answer"),
    ]
    result = aggregate(trace, [5])
    assert result["recall@5"] == 1
    assert result["precision@5"] == 0.2
    assert result["mrr@5"] == 1
    assert result["returned_no_answer@5"] == 1
    assert result["recall_n@5"] == 1
    with pytest.raises(ValueError):
        evaluate_query([], set(), "partial", 5)
