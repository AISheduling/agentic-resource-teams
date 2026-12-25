import copy
import json
from pathlib import Path

import pytest

from nir_project.baseline.llm_baseline import parse_prediction, run_gateway
from nir_project.data_io import Record, read_jsonl
from nir_project.evaluation.metrics import score
from nir_project.evaluation.run_evaluation import diagnostics
from nir_project.extraction.normalization import normalize_name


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
