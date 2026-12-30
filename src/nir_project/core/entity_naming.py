"""Shared representation policy. No reference labels or TEST data are used."""

import re
from typing import Any

from nir_project.core.normalization import name_form

Record = dict[str, Any]

# Only anchored, interpretable suffixes are separated. Keep construction scope,
# resource subtype and material class, rather than truncating at an arbitrary word.
_TRANSPORT = re.compile(r"^(подача|перегрузка|доставка|транспортирование|перемещение)\s+")
_METHOD = re.compile(
    r"\s+(?:на рабоч(?:ее место|ие места)|в ящик\w*|на поддон\w*|"
    r"через\s+|с помощью\s+|посредством\s+|башенн\w*\s+кран\w*|"
    r"автомобильн\w*\s+кран\w*)\b.*$"
)
_STANDARD = re.compile(r"\s+(?:ГОСТ|ТУ|СТО)\s*[0-9][0-9.\-–/]*\*?(?![\w*])", re.I)
_ROLE = re.compile(r"\s+[КK]\s*[-–]\s*\d+$", re.I)
_MARK = re.compile(r"\s+(?:марка\s+)?(?:М|M)\s*[-–]?\s*\d+(?:[.,]\d+)?$", re.I)
_DIMENSIONS = re.compile(
    r"\s+\d+(?:[.,]\d+)?(?:\s*[xх×]\s*\d+(?:[.,]\d+)?){1,2}\s*(?:мм|см|м)\b", re.I
)
_MODEL = re.compile(r"\s+модель\s+[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9./-]*$", re.I)
_DETAIL = re.compile(r"\s+с принудительным побудителем$", re.I)


def work_parts(name: str, main: str | None = None, prose: bool = True, source: str = "") -> Record:
    original = name.strip()
    base = name_form(original)
    detail = None
    if _TRANSPORT.match(base):
        m = _METHOD.search(base)
        if m:
            detail, base = original[m.start() :].strip(), base[: m.start()].strip()
    # Ordinary named masonry techniques inherit the actual card scope.
    # Explicit other operations (control, reinforcement, supply, etc.) do not.
    if prose and main and name_form(main).startswith("кладка "):
        technique = re.match(
            r"^кладка (?:тычков\w*|ложков\w*|наружной версты|внутренней версты|забутк\w*)",
            base,
        )
        if technique and not (
            ("наружн" in base and "внутренн" in name_form(main))
            or ("внутренн" in base and "наружн" in name_form(main))
        ):
            detail, base = original, name_form(main)
    if re.fullmatch(r"(?:подача|перегрузка|доставка) раствора", base) and re.search(
        r"кладочн\w*\s+раствор", source, re.I
    ):
        base = base.replace(" раствора", " кладочного раствора")
    return {"original_name": original, "canonical_name": base, "operation_detail": detail}


def resource_parts(
    name: str, kind: str, quote: str, cells: Record | None = None, mention: str | None = None
) -> Record:
    original = name.strip()
    # Literal mention is stronger than the model's normalized label.
    surface = None
    if isinstance(mention, str) and mention.strip():
        found = re.search(re.escape(mention), quote, re.I)
        if found:
            surface = found.group()
    data = cells or {}
    model = data.get("model")
    brand = data.get("brand")
    if brand and name_form(str(brand)) == "по проекту":
        brand = None
    standard = None
    spec = None
    dimensions = None
    role = None
    base = original
    m = _STANDARD.search(base)
    if m and m.group().strip().casefold() in quote.casefold():
        standard = m.group().strip()
        base = (base[: m.start()] + base[m.end() :]).strip()
    if kind == "labor" and (m := _ROLE.search(base)):
        role = m.group().strip()
        base = base[: m.start()].strip()
    if (
        kind == "material"
        and (m := _MARK.search(base))
        and m.group().strip().casefold() in quote.casefold()
    ):
        brand = brand or m.group().strip()
        base = base[: m.start()].strip()
    if (
        kind == "equipment"
        and (m := _DETAIL.search(base))
        and m.group().strip().casefold() in quote.casefold()
    ):
        spec = m.group().strip()
        base = base[: m.start()].strip()
    m = _DIMENSIONS.search(base)
    if m and m.group().strip().casefold() in quote.casefold():
        dimensions = m.group().strip()
        base = (base[: m.start()] + base[m.end() :]).strip()
    if (m := _MODEL.search(base)) and m.group().strip().casefold() in quote.casefold():
        model = model or m.group().strip()
        base = base[: m.start()].strip()
    # Model/brand cells are evidence only from the same PDF row.
    technical = {
        k: v
        for k, v in {
            "standard": standard,
            "specification": spec,
            "performer_role": role,
            "dimensions": dimensions,
        }.items()
        if v
    }
    if model is not None and not str(model).strip():
        model = None
    return {
        "original_name": surface or original,
        "original_name_origin": "source_mention" if surface else "model_label",
        "model_name": original,
        "canonical_name": name_form(base),
        "brand": brand,
        "model": model,
        "technical_characteristics": technical,
        "evidence_quote": quote,
    }


def role_hints(text: str) -> list[Record]:
    """Surface-only prompts for potentially overlooked auxiliary equipment.

    No link or resource is inserted by this function; the model must decide
    whether the object is used and which operation it belongs to.
    """
    if not re.search(r"подач|перегруз|транспорт|достав|перемещ|поднима", text, re.I):
        return []
    found = []
    for m in re.finditer(
        r"\b(?:в|на|через|с помощью)\s+"
        r"(?:ящик\w*|контейнер\w*|поддон\w*|кассет\w*|бункер\w*|лоток\w*|тар\w*)\b",
        text,
        re.I,
    ):
        found.append({"mention": m.group(), "role": "possible_transport_aid_not_cargo"})
    return found


def excluded_role(work: str, resource: str, kind: str, quote: str) -> str | None:
    """High-precision check only for an explicitly named object of the operation."""
    from nir_project.core.grounding import match_words

    operation = work_parts(work, None, False)["canonical_name"]
    if kind == "material" and _TRANSPORT.match(operation) and match_words(resource, operation):
        # The same material might be used in a separate actual operation;
        # that is a different work relation, not the cargo relation.
        return "transported_cargo_not_consumed_material"
    if (
        kind == "equipment"
        and re.match(r"^(?:снятие|демонтаж|разборка)\b", operation)
        and match_words(resource, operation)
    ):
        # Do not filter an explicitly separate means of work.
        for m in re.finditer(r"(?:с помощью|посредством)\s+([^.;]+)", quote, re.I):
            if match_words(resource, m[1]):
                return None
        return "object_of_removal_not_equipment"
    return None
