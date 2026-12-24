"""Complete missing private DEV query drafts in a new, resumable round."""

import argparse
import hashlib
import json
from pathlib import Path

from nir_project.baseline.gateway import Gateway, Journal, Sender, json_answer
from nir_project.data_io import Record, read_jsonl, write_jsonl

MODEL = "iairlab/qwen3-8b"
TARGET = 8
MAX_TOKENS = 4096


def key(query: str) -> str:
    return " ".join(query.split()).casefold()


def collect(reply: Record, existing: list[str]) -> list[str]:
    """Accept only complete JSON with distinct nonempty strings, within the quota."""
    try:
        queries = json_answer(reply)["queries"]
    except (ValueError, KeyError, TypeError):
        return []
    if not isinstance(queries, list):
        return []
    seen = {key(q) for q in existing}
    result: list[str] = []
    for query in queries:
        if not isinstance(query, str) or not key(query) or key(query) in seen:
            continue
        if len(existing) + len(result) >= TARGET:
            break
        seen.add(key(query))
        result.append(query.strip())
    return result


def build_plan(inputs: list[Record], base: list[Record]) -> list[Record]:
    parents: dict[str, Record] = {}
    for row in inputs:
        parent = row["parent_id"]
        if not parent.startswith("DEV-"):
            raise ValueError("DEV only")
        if parent in parents and parents[parent]["relevant"] != row["relevant"]:
            raise ValueError("inconsistent parent relevance")
        parents.setdefault(parent, row)
    if (
        not parents
        or len(base) != len(parents)
        or {row["parent_id"] for row in base} != set(parents)
    ):
        raise ValueError("base drafts must contain every DEV parent exactly once")

    requests = []
    for row in base:
        parent = row["parent_id"]
        source = parents[parent]
        if row["relevant"] != source["relevant"]:
            raise ValueError(f"{parent}: relevance mismatch")
        queries = row["queries"]
        if (
            not isinstance(queries, list)
            or len(queries) > TARGET
            or not all(isinstance(q, str) and key(q) for q in queries)
            or len({key(q) for q in queries}) != len(queries)
        ):
            raise ValueError(f"{parent}: invalid base queries")
        missing = TARGET - len(queries)
        if not missing:
            continue
        prompt = (
            f"Сгенерируй ровно {missing} новых поисковых запросов "
            "для поиска того же фрагмента строительной документации. "
            "Сохрани смысл, ограничения и все числовые значения исходного запроса. "
            "Не добавляй новые факты, ответы, коды норм или другие работы. "
            "Используй разные естественные формулировки: перестановку слов, "
            "вопросительные и именные конструкции, допустимые синонимы. "
            "Не повторяй уже имеющиеся варианты и избегай дубликатов между новыми. "
            f"В ответе ровно {missing} непустых строк в массиве queries. "
            'Верни только JSON-объект {"queries": ["..."]}, без Markdown. '
            "Исходный запрос: "
            + source["query"]
            + "\nУже полученные варианты: "
            + json.dumps(queries, ensure_ascii=False)
        )
        requests.append({"parent_id": parent, "missing": missing, "prompt": prompt})
    return requests


def merge(base: list[Record], journal: Journal | None, output: Path) -> list[Record]:
    result = []
    for row in base:
        parent = row["parent_id"]
        previous = list(row["queries"])
        reply = journal.rows.get(parent, {}) if journal else {}
        added = collect(reply, previous)
        queries = previous + added
        history = list(row.get("additional_topup_history", []))
        if reply:
            history.append(
                {
                    "request_id": reply["request_id"],
                    "journal_signature": reply["run_signature"],
                    "model": MODEL,
                    "added": len(added),
                    "error": reply.get("error"),
                }
            )
        result.append(
            {
                **row,
                "queries": queries,
                "missing": TARGET - len(queries),
                "current_round_added": len(added),
                "additional_topup_history": history,
                "review_status": "draft",
            }
        )
    write_jsonl(output, result)
    return result


def execute(
    requests: list[Record],
    base: list[Record],
    journal: Journal,
    output: Path,
    sender: Sender,
) -> None:
    for request in requests:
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
            merge(base, journal, output)
            print(f"{parent}: {type(exc).__name__}; stopped, progress saved", flush=True)
            raise SystemExit(1) from None
        journal.append(parent, record)
        result = merge(base, journal, output)
        updated = next(row for row in result if row["parent_id"] == parent)
        print(f"{parent}: {len(updated['queries'])}/{TARGET} drafts", flush=True)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        default=Path("data/prepared/retrieval/dev_synthetic_candidates.jsonl"),
    )
    p.add_argument(
        "--base-drafts",
        type=Path,
        default=Path("data/prepared/retrieval/llm_recovered_draft.jsonl"),
    )
    p.add_argument(
        "--journal",
        type=Path,
        default=Path("results/local/dev_queries_round2_journal.jsonl"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/prepared/retrieval/llm_recovered_round2_draft.jsonl"),
    )
    p.add_argument("--complete", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--execute-night", action="store_true")
    p.add_argument("--allow-source-transfer", action="store_true")
    a = p.parse_args()
    if len({x.resolve() for x in (a.input, a.base_drafts, a.journal, a.output)}) != 4:
        p.error("input, base drafts, journal, and output must be distinct")
    if a.complete and not (a.execute_night and a.allow_source_transfer):
        p.error("Confirm the approved night window and permission to transfer source data")
    base = read_jsonl(a.base_drafts)
    requests = build_plan(read_jsonl(a.input), base)
    protocol = {
        "stage": "dev_query_additional_topup_v1",
        "base_sha256": sha(a.base_drafts),
        "input_sha256": sha(a.input),
        "model": MODEL,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "target_per_parent": TARGET,
        "requests": requests,
    }
    if a.no_thinking:
        protocol["enable_thinking"] = False
    journal = Journal(a.journal, protocol) if a.complete or a.journal.exists() else None
    starting_count = sum(len(row["queries"]) for row in base)
    print(f"Base: {starting_count}/{TARGET * len(base)} drafts", flush=True)
    if a.complete and journal is not None:
        merge(base, journal, a.output)
        if any(r["parent_id"] not in journal.rows for r in requests):
            execute(
                requests,
                base,
                journal,
                a.output,
                Gateway(enable_thinking=False if a.no_thinking else None),
            )
    result = merge(base, journal, a.output)
    total = sum(len(row["queries"]) for row in result)
    print(f"New drafts this round: {total - starting_count}")
    print(f"Total distinct per parent: {total}/{TARGET * len(result)}")
    print(f"Missing: {TARGET * len(result) - total}")
    print("Manual semantic review required; no TEST data used.")


if __name__ == "__main__":
    main()
