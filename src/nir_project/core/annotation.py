"""Prepare/annotate DEV-only real fragments, then compute conservative consensus."""

import random
import re
from collections import defaultdict
from pathlib import Path

from nir_project.baseline.gateway import MODELS, Journal, Sender, json_answer
from nir_project.core.prepare_dataset import prepare_row
from nir_project.core.schema import validate
from nir_project.core.voting import vote
from nir_project.data_io import Record, method_input
from nir_project.retrieval.corpus import Page
from nir_project.retrieval.passages import split_page

TRIGGER = re.compile(
    r"каменщик|разряд|машинист|трудозатрат|чел[.-]|кран|подмост|раствор|кирпич|инструмент",
    re.I,
)


def candidates(
    pages: list[Page], dev: list[Record], test: list[Record], count: int, seed: int = 42
) -> list[Record]:
    allowed = {row["doc_id"] for row in dev}
    held_out = {row["doc_id"] for row in test}
    if not allowed or not held_out or allowed & held_out:
        raise ValueError("DEV and TEST document split must be disjoint")
    # Use only actual DEV pages. No TEST text is sent or used for selection.
    dev_pages = [p for p in pages if p.doc_id in allowed]
    old = defaultdict(list)
    for row in dev:
        loc = row["text_locator"]
        old[(row["doc_id"], row["page"])].append((loc["start"], loc["end"]))
    buckets: dict[str, list[Record]] = defaultdict(list)
    seen = {" ".join(r["text"].casefold().split()) for r in dev}
    for page in dev_pages:
        for frag in split_page(page):
            text = frag.text.strip()
            normalized = " ".join(text.casefold().split())
            if len(text) < 45 or normalized in seen:
                continue
            if any(
                frag.start < end and start < frag.end
                for start, end in old[(page.doc_id, page.number)]
            ):
                continue
            try:
                row = prepare_row(
                    {
                        "fragment_id": "DEV-AUTO-" + frag.id,
                        "doc_id": frag.doc_id,
                        "page": frag.page,
                        "text": text,
                        "relations": None,
                    },
                    dev_pages,
                )
            except ValueError:
                continue
            row["review_status"] = "unlabeled"
            buckets[frag.doc_id].append(row)
            seen.add(normalized)
    rng = random.Random(seed)
    for rows in buckets.values():
        rng.shuffle(rows)
        rows.sort(key=lambda r: not bool(TRIGGER.search(r["text"])))
    result: list[Record] = []
    # Round-robin documents, with trigger-containing spans first.
    while len(result) < count and any(buckets.values()):
        for doc in sorted(buckets):
            if buckets[doc] and len(result) < count:
                result.append(buckets[doc].pop(0))
    if len(result) != count:
        raise ValueError(f"only {len(result)} distinct eligible candidates; requested {count}")
    return result


def run_annotation(
    rows: list[Record],
    journal_path: Path,
    sender: Sender,
    max_tokens: int = 4096,
    limit: int | None = None,
) -> list[Record]:
    prompt = Path("configs/prompts/annotation.txt").read_text(encoding="utf-8")
    if any(
        not row["fragment_id"].startswith("DEV-AUTO-") or row.get("relations") is not None
        for row in rows
    ):
        raise ValueError("only unlabeled DEV-AUTO rows are accepted")
    if len({r["fragment_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate candidates")
    import json

    requests = [
        (row["fragment_id"], prompt + "\n" + json.dumps(method_input(row), ensure_ascii=False))
        for row in rows
    ]
    journal = Journal(
        journal_path,
        {"requests": requests, "models": MODELS, "temperature": 0, "max_tokens": max_tokens},
    )
    selected = rows if limit is None else rows[:limit]
    for row, (fid, text) in zip(selected, requests[: len(selected)], strict=True):
        for model in MODELS:
            rid = fid + "|" + model
            if rid in journal.rows:
                continue
            result: Record = {"fragment_id": fid, "model": model}
            try:
                result.update(sender(model, text, max_tokens))
            except Exception as exc:
                journal.append(rid, {**result, "error": type(exc).__name__})
                raise RuntimeError(
                    "Gateway request failed; inspect journal before resuming"
                ) from None
            try:
                result["relations"] = validate(json_answer(result)["relations"], row["text"])
            except (ValueError, TypeError, KeyError) as exc:
                result["error"] = type(exc).__name__
            journal.append(rid, result)
    return [
        vote(row, {m: journal.rows[row["fragment_id"] + "|" + m] for m in MODELS})
        for row in rows
        if all(row["fragment_id"] + "|" + m in journal.rows for m in MODELS)
    ]
