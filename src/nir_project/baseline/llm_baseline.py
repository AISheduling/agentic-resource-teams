"""Prepare or execute B0–B2 with an identical source-derived input."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

from nir_project.baseline.gateway import Gateway, Journal, Sender, json_answer
from nir_project.data_io import Record, method_input, prediction_record, read_jsonl, write_jsonl
from nir_project.extraction.normalization import load_dictionary
from nir_project.extraction.schema import validate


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


def run_gateway(
    rows: list[Record],
    requests: list[Record],
    output: Path,
    model: str,
    sender: Sender,
    max_tokens: int = 4096,
) -> None:
    journal = Journal(
        output,
        {
            "backend": "lab_gateway",
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "requests": requests,
        },
    )
    for row, request in zip(rows, requests, strict=True):
        fid = row["fragment_id"]
        if fid in journal.rows:
            continue
        result = {
            **request,
            "model": model,
            "backend": "lab_gateway",
            "temperature": 0,
            "max_output_tokens": max_tokens,
        }
        try:
            result.update(sender(model, request["prompt"], max_tokens))
        except Exception as exc:
            journal.append(fid, {**result, "error": type(exc).__name__, "relations": []})
            raise RuntimeError(
                "Gateway request failed; inspect local journal before resuming"
            ) from None
        try:
            relations = validate(json_answer(result)["relations"], row["text"])
            result.update(prediction_record(row, relations))
        except (ValueError, KeyError, TypeError) as exc:
            result.update(error=type(exc).__name__, relations=[])
        journal.append(fid, result)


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
        run_gateway(rows, requests, a.output, a.model, Gateway(), a.max_tokens)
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
