"""Prepare or execute B0–B2 with an identical source-derived input."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from nir_project.baseline.gateway import (
    Gateway,
    Journal,
    Sender,
    WindowClosedError,
    error_metadata,
    json_answer,
)
from nir_project.data_io import Record, method_input, prediction_record, read_jsonl, write_jsonl
from nir_project.extraction.normalization import load_dictionary
from nir_project.extraction.schema import normalize_representation, validate


def prepare(rows: list[Record], configuration: str) -> list[Record]:
    prompt = Path("configs/prompts/extraction.txt").read_text(encoding="utf-8")
    if configuration != "B0":
        names = (
            ["general"]
            if configuration == "B1"
            else ["general", "construction", "masonry", "triggers"]
        )
        prompt += "\nСправочные знания (не источник фактов): " + json.dumps(
            {name: load_dictionary(name) for name in names}, ensure_ascii=False
        )
    return [
        {
            "fragment_id": row["fragment_id"],
            "configuration": configuration,
            "prompt": prompt + "\n" + json.dumps(method_input(row), ensure_ascii=False),
        }
        for row in rows
    ]


def parse_prediction(row: Record, result: Record) -> Record:
    """Keep valid independent relations; report every rejected relation."""
    try:
        relations = json_answer(result)["relations"]
        if not isinstance(relations, list):
            raise ValueError("relations must be a list")
    except (ValueError, KeyError, TypeError) as exc:
        return {
            **result,
            "error": type(exc).__name__,
            "error_detail": str(exc),
            "status": "invalid_response",
            "relations": [],
        }
    valid, rejected = [], []
    repaired = 0
    # Alternative groups are indivisible: if a member is invalid, reject its group.
    invalid_groups = set()
    for i, relation in enumerate(relations):
        try:
            if not isinstance(relation, dict):
                raise ValueError("relation must be an object")
            normalized = normalize_representation(relation)
            validate([normalized], row["text"])
            repaired += int(normalized != relation)
            valid.append((i, normalized))
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append({"index": i, "reason": str(exc)})
            if isinstance(relation, dict) and isinstance(relation.get("variant_id"), str):
                invalid_groups.add(relation["variant_id"])
    kept = []
    for i, relation in valid:
        if relation.get("variant_id") in invalid_groups:
            rejected.append({"index": i, "reason": "incomplete alternative group"})
        else:
            kept.append(relation)
    return {
        **result,
        **prediction_record(row, kept),
        "status": "partial" if rejected and kept else "invalid_response" if rejected else "ok",
        "rejected_relations": rejected,
        "representation_repairs": repaired,
    }


def run_gateway(
    rows: list[Record],
    requests: list[Record],
    output: Path,
    model: str,
    sender: Sender,
    max_tokens: int = 4096,
    retry_transient: int = 0,
) -> None:
    if retry_transient not in (0, 1):
        raise ValueError("at most one transient retry per invocation")
    if len(rows) != len(requests) or len({r["fragment_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate IDs or mismatching request count")
    if any(r["fragment_id"] != q["fragment_id"] for r, q in zip(rows, requests, strict=True)):
        raise ValueError("request IDs do not match source rows")
    protocol = {
        "version": "extraction-v2",
        "backend": "lab_gateway",
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "retry_transient": retry_transient,
        "gateway": sender.protocol() if isinstance(sender, Gateway) else {"mock": True},
        "requests": requests,
    }
    journal = Journal(output, protocol)
    attempts = Journal(output.with_name(output.stem + ".attempts.jsonl"), protocol)
    by_fragment: dict[str, list[Record]] = {}
    for attempt in attempts.rows.values():
        by_fragment.setdefault(attempt["fragment_id"], []).append(attempt)
    for row, request in zip(rows, requests, strict=True):
        fid = row["fragment_id"]
        if fid in journal.rows:
            continue
        history = by_fragment.get(fid, [])
        # Recover an already received reply after a crash between journal writes.
        if history and history[-1].get("status") in {"ok", "partial", "invalid_response"}:
            previous = {
                k: v for k, v in history[-1].items() if k not in {"request_id", "run_signature"}
            }
            journal.append(fid, previous)
            continue
        for retry_index in range(retry_transient + 1):
            result = {
                **request,
                "model": model,
                "backend": "lab_gateway",
                "temperature": 0,
                "max_output_tokens": max_tokens,
                "attempt": len(history) + retry_index + 1,
                "gateway_config": protocol["gateway"],
            }
            attempt_id = f"{fid}#{len(history) + retry_index + 1}"
            print(
                f"{fid} attempt {len(history) + retry_index + 1} ({len(journal.rows)}/{len(rows)})",
                flush=True,
            )
            started = time.perf_counter()
            try:
                result.update(sender(model, request["prompt"], max_tokens))
            except WindowClosedError:
                raise
            except Exception as exc:
                attempts.append(
                    attempt_id,
                    {
                        **result,
                        **error_metadata(exc),
                        "status": "transport_error",
                        "elapsed_seconds": time.perf_counter() - started,
                    },
                )
                info = error_metadata(exc)
                if (
                    retry_index < retry_transient
                    and info["error"] in {"APIConnectionError", "APITimeoutError"}
                    and info.get("http_status") != 429
                ):
                    print("Transient failure; waiting 60 seconds before one retry", flush=True)
                    time.sleep(60)
                    continue
                # Never keep calling after HTTP 429.
                raise RuntimeError(
                    f"Gateway paused: {type(exc).__name__}; inspect attempts journal, then resume"
                ) from None
            result = parse_prediction(row, result)
            attempts.append(attempt_id, result)
            journal.append(fid, result)
            print(f"  {result['status']}; {len(result['relations'])} relations", flush=True)
            break


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--config", choices=["B0", "B1", "B2"], default="B0")
    p.add_argument(
        "--backend", choices=["ollama", "openai", "litellm", "lab_gateway"], default="ollama"
    )
    p.add_argument("--execute-night", action="store_true")
    p.add_argument("--allow-source-transfer", action="store_true")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--interval", type=float, default=13.0)
    p.add_argument("--retry-transient", type=int, choices=[0, 1], default=1)
    p.add_argument("--end-at", help="Approved cutoff, ISO 8601 with timezone")
    a = p.parse_args()
    rows = read_jsonl(a.input)
    requests = prepare(rows, a.config)
    if a.prepare:
        write_jsonl(a.output, requests)
        return
    if not a.model:
        p.error("--model required")
    if a.backend == "lab_gateway":
        if not (a.execute_night and a.allow_source_transfer):
            p.error("Confirm approved night window and source transfer")
        if not 1 <= a.max_tokens <= 4096:
            p.error("max-tokens must be between 1 and 4096")
        if len({row["fragment_id"] for row in rows}) != len(rows):
            p.error("duplicate fragment IDs")
        if not a.end_at:
            p.error("--end-at with timezone required for lab execution")
        end_at = datetime.fromisoformat(a.end_at)
        try:
            run_gateway(
                rows,
                requests,
                a.output,
                a.model,
                Gateway(
                    interval=a.interval,
                    enable_thinking=False if a.no_thinking else None,
                    timeout=a.timeout,
                    end_at=end_at,
                ),
                a.max_tokens,
                a.retry_transient,
            )
        except WindowClosedError as exc:
            p.exit(2, f"{exc}; progress saved\n")
        return
    seed = int(os.getenv("SEED", "42"))
    if a.backend == "openai" and not os.getenv("OPENAI_API_KEY"):
        p.error("OPENAI_API_KEY required")
    for row, result in zip(rows, requests, strict=True):
        result["model"] = a.model
        result["backend"] = a.backend
        result["seed"] = seed
        result["temperature"] = 0
        result["max_output_tokens"] = 4096
        started = time.perf_counter()
        try:
            if a.backend == "ollama":
                payload = dict(
                    model=a.model,
                    prompt=result["prompt"],
                    stream=False,
                    format="json",
                    options=dict(temperature=0, seed=seed, num_predict=4096, num_ctx=8192),
                )
                req = Request(
                    "http://localhost:11434/api/generate",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=600) as response:
                    body = json.load(response)
                result.update(
                    raw=body["response"],
                    input_tokens=body.get("prompt_eval_count"),
                    output_tokens=body.get("eval_count"),
                )
            else:
                from litellm import completion

                model_name = f"openai/{a.model}" if a.backend == "openai" else a.model
                response_api = completion(
                    model=model_name,
                    messages=[{"role": "user", "content": result["prompt"]}],
                    temperature=0,
                    seed=seed,
                    max_tokens=4096,
                    response_format={"type": "json_object"},
                )
                usage = response_api.usage
                result.update(
                    raw=response_api.choices[0].message.content,
                    input_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                )
            result.update(
                prediction_record(
                    row, validate(json.loads(result["raw"])["relations"], row["text"])
                )
            )
        except Exception as exc:
            result.update(error=str(exc), relations=[])
        finally:
            result["elapsed_seconds"] = time.perf_counter() - started
    write_jsonl(a.output, requests)


if __name__ == "__main__":
    main()
