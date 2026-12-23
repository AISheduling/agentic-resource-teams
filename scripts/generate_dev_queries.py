"""Generate LLM paraphrase candidates from DEV only; no changes to source or gold."""

import argparse
import json
from pathlib import Path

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
    a = p.parse_args()
    rows = requests(read_jsonl(a.input))
    if a.prepare:
        write_jsonl(a.output, rows)
        return
    if not a.model:
        p.error("--model required unless --prepare")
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
