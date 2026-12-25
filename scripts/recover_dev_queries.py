"""Recover and top up private DEV query drafts without repeating the original run."""

import argparse
import hashlib
import json
from pathlib import Path

from nir_project.baseline.gateway import Gateway, Journal, Sender, json_answer
from nir_project.data_io import Record, read_jsonl, write_jsonl

MODEL = "iairlab/qwen3-8b"
TARGET = 8
MAX_TOKENS = 4096


def normalized(query: str) -> str:
    return " ".join(query.split()).casefold()


def take_queries(reply: Record, existing: list[str]) -> list[str]:
    """Recover only complete JSON replies; keep at most eight unique strings."""
    try:
        queries = json_answer(reply)["queries"]
    except (ValueError, TypeError, KeyError):
        return []
    if not isinstance(queries, list):
        return []
    seen = {normalized(q) for q in existing}
    result: list[str] = []
    for query in queries:
        if not isinstance(query, str) or not normalized(query):
            continue
        key = normalized(query)
        if key in seen:
            continue
        if len(existing) + len(result) >= TARGET:
            break
        seen.add(key)
        result.append(query.strip())
    return result


def plan(input_rows: list[Record], base_rows: list[Record]) -> tuple[list[Record], list[Record]]:
    parents: dict[str, Record] = {}
    for row in input_rows:
        parent = row["parent_id"]
        if not parent.startswith("DEV-"):
            raise ValueError("DEV only")
        if parent in parents and parents[parent]["relevant"] != row["relevant"]:
            raise ValueError("inconsistent relevance for parent")
        parents.setdefault(parent, row)
    if not parents:
        raise ValueError("empty DEV input")

    base: dict[str, Record] = {}
    for row in base_rows:
        parent = row["parent_id"]
        if parent not in parents or parent in base or row["model"] != MODEL:
            raise ValueError("unexpected parent, duplicate, or model in original journal")
        if row["relevant"] != parents[parent]["relevant"]:
            raise ValueError("original journal relevance differs from input")
        base[parent] = row

    recovered: list[Record] = []
    requests: list[Record] = []
    for parent, row in parents.items():
        prior = base.get(parent, {})
        queries = take_queries(prior, [])
        strict_count = len(queries) if not prior.get("error") else 0
        recovered.append(
            {
                "parent_id": parent,
                "queries": queries,
                "relevant": row["relevant"],
                "source_locator": row.get("source_locator"),
                "judgment": "partial",
                "review_status": "draft",
                "generation": "llm_recovery",
                "original_error": prior.get("error"),
                "original_request_id": prior.get("request_id"),
                "strict_count": strict_count,
                "recovered_count": len(queries) - strict_count,
            }
        )
        missing = TARGET - len(queries)
        if missing:
            prompt = (
                f"Сформулируй ровно {missing} различных поисковых запросов. "
                "Домен: кирпичная кладка. Сохрани смысл, ограничения и все числа исходного "
                "запроса; не добавляй новые факты, ответы или коды норм. "
                "Не повторяй уже имеющиеся запросы и не повторяйся внутри списка. "
                "Каждый элемент должен быть непустой строкой. Ответ только JSON: "
                '{"queries": ["..."]}, без Markdown. '
                "Исходный запрос: "
                + row["query"]
                + "\nУже имеющиеся варианты: "
                + json.dumps(queries, ensure_ascii=False)
            )
            requests.append({"parent_id": parent, "missing": missing, "prompt": prompt})
    return recovered, requests


def summarize(recovered: list[Record], journal: Journal | None, output: Path) -> list[Record]:
    result: list[Record] = []
    for row in recovered:
        prior = list(row["queries"])
        reply = journal.rows.get(row["parent_id"], {}) if journal else {}
        additional = take_queries(reply, prior)
        queries = prior + additional
        result.append(
            {
                **row,
                "queries": queries,
                "topup_count": len(additional),
                "topup_error": reply.get("error"),
                "topup_request_id": reply.get("request_id"),
                "missing": TARGET - len(queries),
            }
        )
    write_jsonl(output, result)
    return result


def complete(
    requests: list[Record],
    recovered: list[Record],
    journal: Journal,
    output: Path,
    sender: Sender,
    limit: int | None,
) -> None:
    selected = requests if limit is None else requests[:limit]
    for request in selected:
        parent = request["parent_id"]
        if parent in journal.rows:
            continue
        record = {**request, "model": MODEL}
        try:
            record.update(sender(MODEL, request["prompt"], MAX_TOKENS))
        except Exception as exc:
            journal.append(
                parent,
                {
                    **record,
                    "error": type(exc).__name__,
                    "status_code": getattr(exc, "status_code", None),
                },
            )
            summarize(recovered, journal, output)
            print(f"{parent}: {type(exc).__name__}; stopped, progress saved", flush=True)
            raise SystemExit(1) from None
        journal.append(parent, record)
        result = summarize(recovered, journal, output)
        item = next(r for r in result if r["parent_id"] == parent)
        print(f"{parent}: {len(item['queries'])}/{TARGET} drafts", flush=True)


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", type=Path, default=Path("data/prepared/retrieval/dev_synthetic_candidates.jsonl")
    )
    p.add_argument(
        "--base-journal", type=Path, default=Path("results/local/dev_queries_journal.jsonl")
    )
    p.add_argument(
        "--journal", type=Path, default=Path("results/local/dev_queries_topup_journal.jsonl")
    )
    p.add_argument(
        "--output", type=Path, default=Path("data/prepared/retrieval/llm_recovered_draft.jsonl")
    )
    p.add_argument("--complete", action="store_true")
    p.add_argument("--limit", type=int, help="Process only the fixed prefix of top-up requests")
    p.add_argument("--execute-night", action="store_true")
    p.add_argument("--allow-source-transfer", action="store_true")
    a = p.parse_args()
    if len({x.resolve() for x in (a.input, a.base_journal, a.journal, a.output)}) != 4:
        p.error("input, journals, and output must be distinct paths")
    if a.complete and not (a.execute_night and a.allow_source_transfer):
        p.error("Confirm the approved night window and permission to transfer source data")
    if a.limit is not None and (not a.complete or a.limit < 1):
        p.error("--limit requires --complete and must be positive")

    base_rows = read_jsonl(a.base_journal)
    recovered, requests = plan(read_jsonl(a.input), base_rows)
    protocol = {
        "stage": "dev_query_topup_v1",
        "base_journal_sha256": file_hash(a.base_journal),
        "input_sha256": file_hash(a.input),
        "model": MODEL,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "target_per_parent": TARGET,
        "requests": requests,
    }
    journal = Journal(a.journal, protocol) if a.complete or a.journal.exists() else None
    if a.complete and journal is not None:
        summarize(recovered, journal, a.output)
        if requests:
            complete(requests, recovered, journal, a.output, Gateway(), a.limit)
    result = summarize(recovered, journal, a.output)
    total = sum(len(r["queries"]) for r in result)
    print(f"Strict original drafts: {sum(r['strict_count'] for r in result)}")
    print(f"Recovered from rejected replies: {sum(r['recovered_count'] for r in result)}")
    print(f"New top-up drafts: {sum(r['topup_count'] for r in result)}")
    print(f"Total distinct per parent: {total}/{TARGET * len(result)}")
    print("Manual semantic review required; no TEST data used.")


if __name__ == "__main__":
    main()
