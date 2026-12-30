"""Shared source-only safeguards; no reference labels used."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from nir_project._engine.contracts import RuntimeNamespace
from nir_project.core.grounding import match_words
from nir_project.data_io import Record


def install(v: RuntimeNamespace, runner: RuntimeNamespace) -> None:
    old_inventory: Callable[..., Record] = v.checked_inventory

    def inventory(reply: Record, row: Record) -> Record:
        obj = v.json_answer(reply)
        # Repair nominalized verbal actions using literal evidence, retaining original IDs.
        for e in obj.get("works", []) if isinstance(obj.get("works"), list) else []:
            if not isinstance(e, dict):
                continue
            name = e.get("name", "")
            if not isinstance(name, str):
                continue
            chunk = next((c for c in v.segments(row) if c["span"] == e.get("span")), None)
            if not chunk:
                continue
            if v.entity_supported(row, e, "work", chunk):
                continue
            # Russian verbal/nominal forms with different suffixes; only known lexical pairs.
            source = chunk["quote"]
            for nominal, verbal in [
                ("прием", "принима"),
                ("приём", "принима"),
                ("выполнение", "выполня"),
                ("перемещение", "перемеща"),
                ("подача", "пода"),
                ("перегрузка", "перегружа"),
            ]:
                if (
                    name.lower().startswith(nominal + " ")
                    and re.search(r"\b" + verbal, source, re.I)
                    and match_words(name.split(" ", 1)[1], source)
                ):
                    # Keep literal source as mention; grounding hook below checks same predicate.
                    e["mention"] = source
                    break
        return old_inventory(dict(reply, raw=json.dumps(obj, ensure_ascii=False)), row)

    old_supported: Callable[..., bool] = v.entity_supported

    def supported(row: Record, e: Record, kind: str, chunk: Record) -> bool:
        if old_supported(row, e, kind, chunk):
            return True
        if kind != "work" or chunk["kind"] != "prose":
            return False
        name = e.get("name", "")
        q = chunk["quote"]
        if not isinstance(name, str) or not name:
            return False
        mention = e.get("mention")
        if mention is not None and (not isinstance(mention, str) or mention not in q):
            return False
        if re.search(r"\d", name):
            return False
        for nominal, verbal in [
            ("прием", "принима"),
            ("приём", "принима"),
            ("выполнение", "выполня"),
            ("перемещение", "перемеща"),
            ("подача", "пода"),
            ("перегрузка", "перегружа"),
        ]:
            if (
                name.lower().startswith(nominal + " ")
                and re.search(r"\b" + verbal, q, re.I)
                and match_words(name.split(" ", 1)[1], q)
            ):
                return True
        return False

    v.entity_supported = supported
    v.checked_inventory = inventory
    old_local: Callable[..., Record] = runner.local_payload

    def local(payload: Record, group: list[str]) -> Record:
        out = old_local(payload, group)
        inv = out.get("inventory")
        if inv is not None and not inv.get("works"):
            out["direct_extraction_required"] = True
        return out

    runner.local_payload = local
    runner.INSTRUCTIONS["primary"] += (
        " Если inventory пуст или нет работ, НЕ возвращай пустой ответ автоматически. "
        "Извлеки непосредственно из spans явные work/name/type/mention без ID; "
        "если утверждения о ресурсе нет, верни items: []. Учитывай грамматические формы "
        "глагола и отглагольного существительного."
    )
    runner.INSTRUCTIONS["review"] += (
        " Если draft пуст, независимо проверь spans и добавь подтвержденные связи с "
        "полными work/name/type/mention. "
        "Условия могут относиться к целому перечислению; цитируй его начало и локальную операцию. "
        "Не присваивай один ID альтернатив разным независимым выборам."
    )
