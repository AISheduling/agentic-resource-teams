"""Source-evidence scope, structured quantities and explicit Boolean choices.
No reference annotations are consulted. Ambiguous scope remains unassigned.
"""

from __future__ import annotations

import hashlib
import re

from nir_project.core.grounding import match_words
from nir_project.core.normalization import name_form
from nir_project.data_io import Record

STOP = re.compile(
    r"^\s*(?:\d+(?:\.\d+)+\s+|[-—–]\s*(?:друг|нов)|итого|всего|однако|затем выполняют другую)", re.I
)
ANAPHOR = re.compile(
    "^\\s*(?:при этом|для (?:этой|данной|указанной) работы|для этого|для "
    "(?:этой|данной|указанной) операции|эта операция|данная операция|указанные работы|эти "
    "работы|при выполнении этих работ|для выполнения (?:этой|данной) операции|в рамках "
    "этой работы)\\b",
    re.I,
)
USE = re.compile(r"использу|применя|необходим|требу|потребу|расходу", re.I)
NEG = re.compile(r"не допуска|запрещ|не использу|не примен", re.I)
ALL = re.compile(
    r"\b(?:все|всех|кажд[а-яё]+)\s+(?:перечисленн\w*\s+|указанн\w*\s+|следующ\w*\s+)?(?:работ\w*|операци\w*)",
    re.I,
)


def continuation(work: Record, resource: Record, chunks: dict[int, Record]) -> bool:
    """An explicit anaphoric chain, not arbitrary proximity."""
    start, end = work["span"], resource["span"]
    a, b = chunks.get(start, {}), chunks.get(end, {})
    if start >= end or end - start > 12 or not match_words(work["name"], a.get("quote", "")):
        return False
    if not match_words(resource["name"], b.get("quote", "")) or not USE.search(b.get("quote", "")):
        return False
    for n in range(start + 1, end + 1):
        c = chunks.get(n, {})
        q = c.get("quote", "")
        if c.get("kind") != "prose" or STOP.search(q) or NEG.search(q) or not ANAPHOR.search(q):
            return False
    return True


def scoped_chunk(
    row: Record,
    item: Record,
    chunk: Record,
    chunks: dict[int, Record],
    inventory: Record | None = None,
) -> Record:
    """Attach literal sources with explicit scope; never take a previous data row's unit."""
    out = dict(chunk, work_context=row.get("context") or "")
    n = chunk["span"]
    work = item["work"]
    contexts = []
    headers = []
    if chunk.get("kind") == "prose":
        # A named condition can govern later explicitly named work even when
        # separated by other sentences. Bare anaphora requires a continuous chain.
        for k in range(max(1, n - 12), min(max(chunks), n + 12) + 1):
            if k == n:
                continue
            c = chunks.get(k, {})
            if c.get("kind") != "prose":
                continue
            q = c.get("quote", "")
            if STOP.search(q) or NEG.search(q):
                continue
            between = [chunks.get(j, {}) for j in range(min(k, n) + 1, max(k, n))]
            if any(z.get("kind") != "prose" or STOP.search(z.get("quote", "")) for z in between):
                continue
            named = match_words(work, q)
            # named predicate must actually announce a condition for the work;
            # mere resource mention in another sentence does not establish scope.
            if (
                named
                and re.search(
                    r"\b(?:выполня\w*|производ\w*|осуществля\w*|допуска\w*|вед[уе]т)\b", q, re.I
                )
                and (
                    not between or ALL.search(q) or all(ANAPHOR.search(z["quote"]) for z in between)
                )
            ):
                contexts.append(q)
            elif k > n and ANAPHOR.search(q) and all(ANAPHOR.search(z["quote"]) for z in between):
                local = [w for w in (inventory or {}).get("works", []) if w["span"] == n]
                if len({name_form(w["name"]) for w in local}) <= 1 and match_words(
                    work, chunk["quote"]
                ):
                    contexts.append(q)
            # Explicit section-wide conditions only for operations within the
            # same contiguous enumerated list, not the next unrelated paragraph.
            elif (
                k < n
                and ALL.search(q)
                and q.rstrip().endswith(":")
                and all(re.match(r"^\s*(?:[-—–•]|\d+[.)])", z["quote"]) for z in between + [chunk])
            ):
                contexts.append(q)
    elif chunk.get("table_id") is not None:
        # table identity prevents units leaking between different tables.
        headers = [
            c["quote"]
            for k, c in chunks.items()
            if k < n
            and c.get("table_id") == chunk["table_id"]
            and isinstance(c.get("content"), dict)
            and c["content"].get("kind") == "header"
        ]
    out["condition_context"] = contexts
    out["table_header_context"] = list(
        dict.fromkeys(
            headers
            + [
                h["quote"]
                for h in chunk.get("verified_headers", [])
                if h.get("table_id") == chunk.get("table_id")
            ]
        )
    )
    return out


def work_volume(work: str, q: str) -> tuple[float, str | None] | None:
    from nir_project._engine.strict_attributes import MEASURE, number, unique, unit_form

    hits = []
    for m in MEASURE.finditer(q):
        pre = q[: m.start()]
        post = q[m.end() :]
        if re.search(r"\b(?:на|из расч[её]та(?: на)?)\s*$", pre, re.I):
            continue
        if re.search(
            r"\b(?:расход\w*|потребность|норм[аы]|масса|толщин\w*|длин\w*|высот\w*)\b[^;.!?]*$",
            pre,
            re.I,
        ):
            continue
        # explicit volume label or quantity predicate, or work followed by
        # colon/dash. Do not accept free numbers next to a material.
        pre_match = match_words(work, pre) and (
            re.search(r"\b(?:объ[её]м|площадь)\s+(?:работ\s*)?[^;:]{0,85}[:=–-]?\s*$", pre, re.I)
            or re.search(
                "\\b(?:составля\\w*|в объ[её]ме|в количестве|выполнен\\w*|предусмотрен\\w*)"
                "\\s*[:=–-]?\\s*$",
                pre,
                re.I,
            )
            or (re.search(r"[:–—]\s*$", pre) and name_form(pre.rstrip(" :–—")) == name_form(work))
        )
        post_match = bool(
            re.search(r"\b(?:выполнить|выполнено|предусмотрено|запланировано)\s*$", pre, re.I)
            and match_words(work, " ".join(post.split()[: len(work.split()) + 1]))
        )
        if pre_match or post_match:
            hits.append((number(m[1]), unit_form(m[2])))
    return unique(hits)


def header_units(headers: list[str], work: str) -> str | None:
    from nir_project._engine.strict_attributes import UNIT, unique, unit_form

    hits = []
    for h in headers:
        for m in re.finditer(
            r"(?:объ[её]м\s+(?:выполняемых\s+)?работ|единиц\w*\s+измерения\s+(?:объ[её]ма\s+)?работ|количество\s+работ)\s*[,:(\[]?\s*("
            + UNIT
            + r")(?=\s|[),.\];]|$)",
            h,
            re.I,
        ):
            hits.append(unit_form(m[1]))
    return unique(hits)


def typed_conditions(item: Record, chunk: Record) -> list[str]:
    """Extract strongly marked constraints without requiring model to report them."""
    from nir_project._engine.strict_attributes import clauses, condition_supported

    found = []
    content = chunk.get("content")
    local = (
        content.get("cells", {}).get("operation", chunk["quote"])
        if isinstance(content, dict)
        else chunk["quote"]
    )
    for q in clauses(local) + chunk.get("condition_context", []):
        if NEG.search(q):
            continue
        candidates = []
        # Parenthetical optional step and operational limits.
        candidates += re.findall(r"\((при необходимости|при наличии[^()]+)\)", q, re.I)
        candidates += re.findall(
            r"\bпри\s+(?:отрицательн\w*|низк\w*|положительн\w*|высок\w*)\s+температур\w*", q, re.I
        )
        candidates += re.findall(
            r"\b(?:при\s+(?:массе|температуре|скорости|влажности)\s+[^,;:.]+(?:[,.]\d+\s*[а-яё°³²]+)?)",
            q,
            re.I,
        )
        # Explicit sequence restrictions; tail ends at a sentence or figure.
        candidates += re.findall(r"\b(?:только\s+)?после\s+[^;.!?]+", q, re.I)
        for c in candidates:
            c = re.split(r"\s*\(рис\b", c, flags=re.I)[0].strip(" ,.")
            if c and condition_supported(item, c, chunk):
                found.append(c)
    return list(dict.fromkeys(found))


def technical_properties(text: str) -> list[dict[str, str]]:
    """Unscored structured metadata: explicit quantities, brands, standards,
    labelled property/value pairs. Never invent a field value from an LLM."""
    found = []
    patterns = {
        "size": "\\b\\d+(?:[,.]\\d+)?\\s*[×хx]\\s*\\d+(?:[,.]\\d+)?(?:\\s*[×хx]\\s*\\d+(?:[,.]\\d+)"
        "?)?\\s*(?:мм|см|м)\\b",
        "diameter": r"(?:диаметр\w*|[Ø⌀])\s*[:=]?\s*\d+(?:[,.]\d+)?\s*(?:мм|см|м)\b",
        "standard": r"\b(?:ГОСТ(?:\s+Р)?|ТУ|СТО)\s*\d[\d.\-/–]*(?:\s*[-–]\s*\d+)?\*?",
        "brand": r"\b(?:марка\s+)?[МMВBDDFД]\s*[-–]?\s*\d+(?:[,.]\d+)?\b",
        "property": "\\b(?:прочность|подвижность|плотность|морозостойкость|влажность|"
        "грузоподъ[её]мность|мощность|давление|температура|скорость)\\s*[:=]?\\s*(?:не менее|не "
        "более|до|от)?\\s*\\d+(?:[,.]\\d+)?\\s*(?:МПа|кПа|Па|кг/м[³3]|т|кг|кВт|Вт|°С|°C|%|с"
        "м|м/с)\\b",
    }
    for field, pattern in patterns.items():
        for m in re.finditer(pattern, text, re.I):
            found.append(dict(field=field, value=m[0], evidence=m[0]))
    return found


def scoped_technical(item: Record, chunk: Record) -> list[Record]:
    cells = chunk.get("content")
    if isinstance(cells, dict):
        from nir_project._engine.strict_attributes import cells_from

        c = cells_from(chunk)
        if item["type"] in c and match_words(item["name"], c[item["type"]]):
            props = technical_properties(
                " ".join(
                    c.get(k, "")
                    for k in (item["type"], "brand", "model", "characteristics", "standard")
                )
            )
            # The dedicated PDF cell is itself authoritative for arbitrary
            # properties, even when no domain-specific regex understands them.
            if c.get("characteristics"):
                props.append(
                    {
                        "field": "pdf_characteristics",
                        "value": c["characteristics"],
                        "evidence": c["characteristics"],
                    }
                )
                for m in re.finditer(
                    r"(?:^|[;\n])\s*([^:;=]{2,70})\s*[:=]\s*([^;\n]+)", c["characteristics"]
                ):
                    props.append(
                        {"field": m[1].strip(), "value": m[2].strip(), "evidence": m[0].strip(" ;")}
                    )
            return props
        return []
    # Only local resource clause and unique mention; do not attribute
    # another resource's specifications across commas/semicolon.
    q = chunk["quote"]
    if not match_words(item["name"], q):
        return []
    matches = [
        s for s in re.split(r";|\n|(?<=[.!?])\s+(?=[А-ЯЁ])", q) if match_words(item["name"], s)
    ]
    if len(matches) != 1:
        return []
    # Only attached label/spec immediately after a resource mention.
    for m in re.finditer(r"[^,;]+", matches[0]):
        if match_words(item["name"], m[0]):
            return [
                p
                for p in technical_properties(m[0])
                if match_words(item["name"], m[0][: m[0].find(p["evidence"])])
            ]
    return []


def explicit_logic_tree(scope: str, rels: list[Record], ids: list[int]) -> Record | None:
    """Parse explicit parentheses and AND/OR connectors after matching unique
    relation mentions. Refuse unknown leaves or ambiguous repeated mentions."""

    def split_top(text: str, op: str) -> list[str] | None:
        depth = 0
        start = 0
        parts = []
        for m in re.finditer(r"\(|\)|\b(?:или|либо|и)\b", text, re.I):
            if m[0] == "(":
                depth += 1
            elif m[0] == ")":
                depth -= 1
            elif depth == 0 and (
                m[0].lower() in ("или", "либо") if op == "OR" else m[0].lower() == "и"
            ):
                parts.append(text[start : m.start()])
                start = m.end()
            if depth < 0:
                return None
        if depth:
            return None
        return parts + [text[start:]]

    def parse(text: str, depth: int = 0) -> Record | None:
        if depth > 12:
            return None
        text = text.strip(" .,:")
        if not text:
            return None
        for op in ("OR", "AND"):
            parts = split_top(text, op)
            if parts is None:
                return None
            if len(parts) > 1:
                cs = [parse(p, depth + 1) for p in parts]
                return {"op": op, "children": cs} if all(cs) else None
        if text.startswith("(") and text.endswith(")"):
            return parse(text[1:-1], depth + 1)
        hits = [i for i in ids if match_words(rels[i]["resource"]["name"], text)]
        return {"relation_index": hits[0]} if len(hits) == 1 else None

    # A common operation prefix is not a conjunctive operand.
    source = scope.split(":", 1)[-1] if ":" in scope else scope
    return parse(source)


def boolean_choices(row: Record, result: Record) -> Record:
    """Preserve AND/OR branch structure as supplemental metadata. The old
    Strict evaluator can only represent flat member sets, so do not flatten
    conjunctions into false alternatives."""
    rels = result["relations"]
    expressions = []
    for match in re.finditer(r"[^;\n]+", row["text"]):
        scope = match[0]
        parts = re.split(r"\b(?:или|либо)\b", scope, flags=re.I)
        if len(parts) < 2 or len(scope) > 1200:
            continue
        for w in sorted({r["work"]["name"] for r in rels}):
            ids = [
                i
                for i, r in enumerate(rels)
                if r["work"]["name"] == w and (r["quote"] in scope or scope in r["quote"])
            ]
            branches = [
                [i for i in ids if match_words(rels[i]["resource"]["name"], p)] for p in parts
            ]
            tree = explicit_logic_tree(scope, rels, ids)

            def leaves(node: Record) -> list[int]:
                if "relation_index" in node:
                    return [node["relation_index"]]
                return [i for c in node["children"] for i in leaves(c)]

            all_leaves = leaves(tree) if tree else []
            complex_tree = bool(
                tree
                and any("children" in c for c in tree.get("children", []))
                and len(all_leaves) == len(set(all_leaves))
            )
            flat_branches = (
                all(branches)
                and sum(map(len, branches)) == len(set(i for b in branches for i in b))
                and any(len(b) > 1 for b in branches)
                and all(
                    len(b) <= 1 or re.search(r"\bи\b|,", p, re.I)
                    for p, b in zip(parts, branches, strict=False)
                )
            )
            if not (complex_tree or flat_branches):
                continue
            group = (
                "logic:"
                + hashlib.sha256((str(match.start()) + w + scope).encode()).hexdigest()[:16]
            )
            members = set(all_leaves) if complex_tree else {i for b in branches for i in b}
            for i in members:
                rels[i]["alternative_logic"] = {
                    "group": group,
                    "operator": "BOOLEAN",
                    "evidence": scope,
                }
            # Avoid an erroneous independent choice in the legacy evaluator.
            # If a model's old label also covers an unrelated edge, retain it
            # as a conflict for adjudication instead of changing that edge.
            labels = {rels[i].get("variant_id") for i in members} - {None}
            if not any(
                r.get("variant_id") in labels and i not in members for i, r in enumerate(rels)
            ):
                for i in members:
                    rels[i]["variant_id"] = None
            expr = {
                "group": group,
                "work": w,
                "op": tree.get("op", "OR") if complex_tree and tree is not None else "OR",
                "tree": tree,
                "evidence": scope,
                "strict_projection": "not_representable",
            }
            if flat_branches and (
                not complex_tree or (tree is not None and tree.get("op") == "OR")
            ):
                expr["branches"] = [{"op": "AND", "relation_indices": b} for b in branches]
            expressions.append(expr)
    result["alternative_expressions"] = expressions
    return result
