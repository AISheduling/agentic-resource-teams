"""Restrict optional role/work suggestions to local clauses; no B3 changes."""

from __future__ import annotations

import re
from collections.abc import Callable

from nir_project._engine.contracts import RuntimeNamespace
from nir_project._engine.norm_geometry import match_words
from nir_project.core.normalization import name_form
from nir_project.data_io import Record


def install(v: RuntimeNamespace, runner: RuntimeNamespace) -> None:
    old: Callable[..., Record] = v.hints

    def hints(method: str, row: Record) -> Record:
        result = old(method, row)
        if method != "B2":
            return result
        # The selected norm context is already verified and its v19.10 FIX
        # prompt contract must be preserved unchanged.
        if row.get("target_norm_code"):
            return result
        clauses = [q for q in re.split(r"[;.!?\n]", row.get("text") or "") if q.strip()]
        ctx = row.get("context") or ""
        if isinstance(result.get("works"), list):
            # A context-only hint is not an assertion. It may aid an explicit
            # roster/table whose local text has no named activity of its own.
            local = [h for h in result["works"] if any(match_words(h, q) for q in clauses)]
            result["works"] = (
                local if local else [h for h in result["works"] if match_words(h, ctx)][:1]
            )
        q = name_form(row.get("text") or "")
        if re.search(r"\bразряд", q):
            result.setdefault("role_cues", {}).setdefault("labor", []).append(
                "Разные разряды одной профессии — разные требования; "
                "номер исполнителя не численность."
            )
        if re.search(r"\b(?:вместимост|емкост|марка|фасет)", q):
            result.setdefault("role_cues", {}).setdefault("equipment", []).append(
                "Вместимость и модель — характеристики средства; "
                "количество и вариант — из своей строки."
            )
        return result

    v.hints = hints
    # Per-batch instruction, not a global mutation: verified norm requests
    # retain exactly the v19.10 FIX prompt contract.
    old_local: Callable[..., Record] = runner.local_payload

    def local_payload(payload: Record, group: list[str]) -> Record:
        local = old_local(payload, group)
        spans = local.get("spans", {})
        if not any(isinstance(c, dict) and c.get("norm_selection") for c in spans.values()):
            local["role_contract_v1911"] = (
                "Профессия и разряд — только из явного заголовка; знания, допуски "
                "и медосмотры не строительные ресурсы. Объект монтажа может быть "
                "встраиваемым материалом, перевозимый груз не расход транспорта."
            )
        return local

    runner.local_payload = local_payload
