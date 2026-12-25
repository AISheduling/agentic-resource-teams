"""Generate LLM paraphrase candidates from DEV only; no changes to source or gold."""

import argparse
import json
from pathlib import Path

from nir_project.baseline.gateway import Gateway, Journal, json_answer
from nir_project.data_io import Record, read_jsonl, write_jsonl


def requests(rows: list[Record]) -> list[Record]:
    parents: dict[str, Record] = {}
    for row in rows:
        if not row["parent_id"].startswith("DEV-"):
            raise ValueError("DEV only")
        parents.setdefault(row["parent_id"], row)
    return [
        dict(
            parent_id=parent,
            relevant=row["relevant"],
            prompt=(
                "Перефразируй поисковый запрос восемью различными способами. "
                "Домен: кирпичная кладка. Сохрани задачу и ограничения, "
                "не добавляй новые факты, значения, ответ или код нормы. "
                'Ответ только JSON: {"queries": ["...", "..."]}. Запрос: ' + row["query"]
            ),
        )
        for parent, row in parents.items()
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", type=Path, default=Path("data/prepared/retrieval/dev_synthetic_candidates.jsonl")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--lab-gateway", action="store_true")
    p.add_argument("--execute-night", action="store_true")
    p.add_argument("--allow-source-transfer", action="store_true")
    p.add_argument("--journal", type=Path)
    a = p.parse_args()
    rows = requests(read_jsonl(a.input))
    if a.prepare:
        write_jsonl(a.output, rows)
        return
    if not a.model:
        p.error("--model required unless --prepare")
    if a.lab_gateway:
        if not (a.execute_night and a.allow_source_transfer and a.journal):
            p.error("Confirm night window and source transfer; specify journal")
        sender = Gateway()
        journal = Journal(
            a.journal, {"rows": rows, "model": a.model, "temperature": 0, "max_tokens": 4096}
        )
        for row in rows:
            parent = row["parent_id"]
            if parent in journal.rows:
                continue
            result = {**row, "model": a.model, "generation": "llm"}
            try:
                result.update(sender(a.model, row["prompt"], 4096))
            except Exception as exc:
                journal.append(parent, {**result, "error": type(exc).__name__})
                raise RuntimeError("Gateway request failed; inspect journal") from None
            try:
                queries = json_answer(result)["queries"]
                if (
                    not isinstance(queries, list)
                    or len(queries) != 8
                    or not all(isinstance(q, str) and q.strip() for q in queries)
                    or len(set(q.strip().casefold() for q in queries)) != 8
                ):
                    raise ValueError("expected 8 distinct queries")
                result.update(queries=queries, review_status="draft")
            except (ValueError, KeyError, TypeError) as exc:
                result.update(error=type(exc).__name__, review_status="failed")
            journal.append(parent, result)
        write_jsonl(a.output, list(journal.rows.values()))
        return
    from litellm import completion

    result = []
    for row in rows:
        try:
            response = completion(
                model=a.model,
                messages=[{"role": "user", "content": row["prompt"]}],
                temperature=0,
                seed=42,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
            queries = json.loads(raw)["queries"]
            if (
                not isinstance(queries, list)
                or len(queries) != 8
                or not all(isinstance(q, str) and q.strip() for q in queries)
                or len(set(queries)) != 8
            ):
                raise ValueError("expected 8 distinct queries")
            result.append(
                {
                    **row,
                    "model": a.model,
                    "queries": queries,
                    "raw": raw,
                    "review_status": "draft",
                    "generation": "llm",
                }
            )
        except Exception as exc:
            result.append({**row, "model": a.model, "error": str(exc), "review_status": "failed"})
    write_jsonl(a.output, result)


if __name__ == "__main__":
    main()
