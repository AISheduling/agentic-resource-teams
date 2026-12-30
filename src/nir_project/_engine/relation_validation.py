"""Conservative evidence decisions; no reference labels or API calls."""

from __future__ import annotations

import re
from copy import deepcopy

from nir_project.data_io import Record
from nir_project.evaluation.metrics import freeze

FIELDS = (
    "grade",
    "count",
    "quantity",
    "unit",
    "per_quantity",
    "per_unit",
    "work_quantity",
    "work_unit",
    "conditions",
    "attributes",
)


def evidence_candidates(
    item: Record, chunk: Record
) -> tuple[Record, dict[str, list[tuple[object, str]]]]:
    from nir_project._engine.strict_attributes import (
        NUMBER,
        UNIT,
        cells_from,
        clauses,
        explicit_attributes,
        local_values,
        match_words,
        number,
        unit_form,
    )

    values = local_values(item, chunk)
    cells = cells_from(chunk)
    texts = clauses(
        cells.get("operation", "") if isinstance(chunk.get("content"), dict) else chunk["quote"]
    )
    texts += [chunk.get("work_context") or ""] + chunk.get("condition_context", [])
    scoped = [s for s in texts if match_words(item["work"], s)]
    attrs: dict[str, list[tuple[object, str]]] = {}
    measures: list[tuple[tuple[float, str | None], str]] = []
    for s in scoped:
        for k, v in explicit_attributes(s).items():
            attrs.setdefault(k, []).append((v, s))
        # Explicit volume label with intervening work name or grammatical modifier.
        if not re.search(r"\b(?:расход|норма|потребность|на каждый)\b", s, re.I):
            m = re.search(
                r"\bобъ[её]м\s+(?:выполняемых\s+)?(?:работ\s*)?[^:;,.]{0,70}?\s*(?:составляет|равен|:|=|—)\s*("
                + NUMBER
                + r")\s*("
                + UNIT
                + r")(?=\s|[.,;)]|$)",
                s,
                re.I,
            )
            if m and number(m[1]) > 0:
                measures.append(((number(m[1]), unit_form(m[2])), s))
        for m in re.finditer(
            r"\bтолщин\w*\s*(?:составляет|равна|равной|:)\s*(" + NUMBER + r")\s*(мм|см|м)\b",
            s,
            re.I,
        ):
            attrs.setdefault("thickness_mm", []).append(
                (number(m[1]) * {"мм": 1, "см": 10, "м": 1000}[m[2].lower()], s)
            )
    if (
        measures
        and len({v for v, _ in measures}) == 1
        and not isinstance(chunk.get("content"), dict)
    ):
        q, u = measures[0][0]
        if all(
            k not in values or values[k] == v for k, v in [("work_quantity", q), ("work_unit", u)]
        ):
            values.update(work_quantity=q, work_unit=u)
    return values, attrs


def validate(item: Record, chunk: Record) -> tuple[Record, list[Record]]:
    from nir_project._engine.context_graph import typed_conditions
    from nir_project._engine.strict_attributes import condition_supported

    values, attrs = evidence_candidates(item, chunk)
    from nir_project._engine.evidence_alignment import decisions

    extra, extra_audit = decisions(item, chunk)
    for field, value in extra.items():
        if field.startswith("attributes."):
            k = field.split(".", 1)[1]
            attrs.setdefault(k, []).append(
                (value, next(d["evidence"][0] for d in extra_audit if d["field"] == field))
            )
        elif field != "conditions" and (field not in values or values[field] == value):
            values[field] = value
    from nir_project._engine.scope_alignment import candidates as scoped_candidates

    for field, entries in scoped_candidates(item, chunk).items():
        if field.startswith("attributes."):
            attrs.setdefault(field.split(".", 1)[1], []).extend(entries)
        elif field != "conditions":
            unique = {freeze(v): v for v, _ in entries}
            if len(unique) == 1 and (
                field not in values or values[field] == next(iter(unique.values()))
            ):
                values[field] = next(iter(unique.values()))
    out = deepcopy(item)
    audit = list(extra_audit)

    def decide(
        field: str, before: object, after: object, status: str, evidence: str | None = None
    ) -> None:
        audit.append(
            dict(field=field, before=before, after=after, status=status, evidence=evidence)
        )

    for field in FIELDS[:-2]:
        before = item.get(field)
        after = values.get(field)
        if after is None:
            out.pop(field, None)
        else:
            out[field] = after
        if before is not None or after is not None:
            decide(
                field,
                before,
                after,
                "unconfirmed"
                if after is None
                else "confirmed"
                if before == after
                else "source_added"
                if before is None
                else "contradicted",
                chunk["quote"] if after is not None else None,
            )
    raw_attributes = item.get("attributes")
    supplied = raw_attributes if isinstance(raw_attributes, dict) else {}
    out["attributes"] = {}
    for k in sorted(set(supplied) | set(attrs)):
        candidates = attrs.get(k, [])
        unique = {freeze(v): v for v, _ in candidates}
        before = supplied.get(k)
        after = next(iter(unique.values())) if len(unique) == 1 else None
        if k in ("volume", "area", "length", "height_mm") and k not in supplied:
            continue
        if after is not None:
            out["attributes"][k] = after
        decide(
            "attributes." + k,
            before,
            after,
            "ambiguous"
            if len(unique) > 1
            else "unconfirmed"
            if after is None
            else "confirmed"
            if before == after
            else "source_added"
            if before is None
            else "contradicted",
            candidates[0][1] if after is not None else None,
        )
    before = item.get("conditions")
    after = before if condition_supported(item, before, chunk) else extra.get("conditions")
    if after is None:
        condition_candidates = typed_conditions(item, chunk)
        # Only literal strings independently verified by the existing scope policy.
        options: list[str] = []
        for c in condition_candidates:
            if isinstance(c, str) and condition_supported(item, c, chunk):
                options.append(c)
        if len(set(options)) == 1:
            after = options[0]
    if after is None:
        out.pop("conditions", None)
    else:
        out["conditions"] = after
    if before is not None or after is not None:
        decide(
            "conditions",
            before,
            after,
            "unconfirmed"
            if after is None
            else "confirmed"
            if before == after
            else "source_added"
            if before is None
            else "replaced_by_supported",
            after,
        )
    return out, audit
