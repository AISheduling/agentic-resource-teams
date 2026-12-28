"""Conservative source checks. Lexical evidence is necessary, not semantic proof."""

import re
from typing import Any

Record = dict[str, Any]


def tokens(s: str) -> list[str]:
    s = s.lower().replace("ё", "е").replace("\xad ", "").replace("\xad", "")
    s = re.sub(r"\bкам(?:ень|ни|ней|нем|ня|ню|нями|нях)\b", "камень", s)
    s = re.sub(r"(?<=[а-яa-z])(?=\d)|(?<=\d)(?=[а-яa-z])", " ", s)
    return re.findall(r"[а-яa-z0-9]+", s)


def similar(a: str, b: str) -> bool:
    if a == b:
        return True
    if a.isdigit() or b.isdigit():
        return False
    # Inflection and action nominalization; no unbounded substring matches.
    common = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        common += 1
    return common >= 4 and common >= min(len(a), len(b)) - 3


def match_words(name: str, source: str) -> bool:
    terms = tokens(name)
    words = tokens(source)
    meaningful = [
        t
        for t in terms
        if len(t) >= 3 and not t.isdigit() and t not in {"для", "при", "или", "под", "над", "без"}
    ]
    if not meaningful:
        return False
    return all(any(similar(t, w) for w in words) for t in meaningful)


def grounded(element: Record, kind: str, chunk: Record, title: str | None, context: str) -> bool:
    name = element.get("name")
    if not isinstance(name, str) or not name.strip() or chunk["kind"] == "non_assertion":
        return False
    q = chunk["quote"]
    content = chunk["content"]
    cells = content.get("cells", {}) if isinstance(content, dict) else {}
    prior = chunk.get("prior_operation")
    if kind == "norm" and any(
        k in cells for k in ("labor_cost_person_min", "labor_cost_person_hour", "time_norm")
    ):
        return any(t in name.lower() for t in ("затрат", "труд", "норм"))
    source = q
    if kind == "work":
        if cells and ("parameter" in cells or chunk["kind"] == "quality_control"):
            source += " контроль проверка измерение"
        source += " " + (title or context)
        if prior:
            source += " " + prior["text"]
    if (
        kind in ("equipment", "labor")
        and prior
        and str(cells.get("operation", "")).lower().startswith("то же")
    ):
        source += " " + prior["text"]
    if kind != "work" and cells:
        # Prevent copying a model code, unrelated row or tolerance as a resource.
        allowed = {
            "labor": ("performers", "operation"),
            "equipment": ("equipment", "operation", "method_and_tools"),
            "material": ("material", "operation"),
            "norm": ("operation", "time_norm", "labor_cost_person_min", "labor_cost_person_hour"),
        }[kind]
        if any(c in cells for c in allowed):
            source = " ".join(str(cells[c]) for c in allowed if c in cells)
            if (
                kind in ("equipment", "labor")
                and prior
                and str(cells.get("operation", "")).lower().startswith("то же")
            ):
                source += " " + prior["text"]
            if kind in ("material", "equipment"):
                source += " " + str(cells.get("brand", cells.get("model", "")))
    mention = element.get("mention")
    if mention is not None and (
        not isinstance(mention, str)
        or " ".join(mention.split()).lower() not in " ".join(source.split()).lower()
    ):
        return False
    if kind == "work" and re.search(r"установ|уклад|монтир|монтаж", source, re.I):
        source += " монтаж установка укладка"
    if kind == "work" and re.search(r"провер|контрол|измер", source, re.I):
        source += " контроль проверка измерение качество"
    if re.search(r"раствор", source, re.I) and re.search(
        r"клад|кирпич", source + " " + (title or context), re.I
    ):
        source += " кладочный"
    if match_words(name, source):
        return True
    # Generic norm names in prose need explicit norm/expense wording.
    if kind == "norm" and any(t in name.lower() for t in ("затрат", "труд", "норм")):
        return bool(
            re.search(
                r"затрат\w* труда|трудозатрат|чел[. -]+(?:мин|ч)|норм[аы] времени", source, re.I
            )
        )
    return False


def nums(value: str) -> list[float]:
    return [float(s.replace(",", ".")) for s in re.findall(r"(?<!\d)\d+(?:[.,]\d+)?", value)]


def table_properties(item: Record, chunk: Record) -> Record:
    x = dict(item)
    content = chunk["content"]
    if not isinstance(content, dict):
        return x
    c = content.get("cells", {})
    kind = chunk["kind"]
    if x["type"] == "norm":
        key = next((k for k in ("labor_cost_person_min", "labor_cost_person_hour") if k in c), None)
        if key:
            values = nums(c[key])
            unit = "чел.-мин" if key.endswith("_min") else "чел.-ч"
            if len(values) == 1:
                x["quantity"] = values[0]
                x["unit"] = unit
            elif values:
                q = x.get("quantity")
                try:
                    q = float(str(q).replace(",", "."))
                except (TypeError, ValueError):
                    q = None
                if q not in values:
                    raise ValueError("ambiguous labor norm: select actual column value")
                x["quantity"] = q
                x["unit"] = unit
    if x["type"] in ("material", "equipment") and x["type"] in c and "quantity" in c:
        values = nums(c["quantity"])
        if len(values) == 1 and match_words(
            x["name"], c[x["type"]] + " " + c.get("brand", c.get("model", ""))
        ):
            if x["type"] == "equipment" and (
                c.get("unit", "шт") in ("шт", "шт.") and values[0].is_integer()
            ):
                x["count"] = int(values[0])
                x.pop("quantity", None)
                x.pop("unit", None)
            else:
                x["quantity"] = values[0]
                if c.get("unit") and "не подтверждена" not in c["unit"]:
                    x["unit"] = c["unit"]
                else:
                    x.pop("unit", None)
                if kind == "materials_per_m3":
                    x["per_quantity"] = 1
                    x["per_unit"] = "м³"
    if (
        kind == "labor_graph"
        and x["type"] == "labor"
        and re.fullmatch(r"каменщик", x["name"].strip(), re.I)
    ):
        roles = re.findall(r"каменщик\s*[КK]\s*[-–]\s*\d+", c.get("performers", ""), re.I)
        if roles:
            x["count"] = len(roles)
    return x
