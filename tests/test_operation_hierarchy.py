"""Regression cases from physical card headings, without gold or API."""

from nir_project._engine.operation_hierarchy import (
    DOC,
    apply,
    canonical_condition,
    card_scope,
    cards,
)
from nir_project._engine.source_rows import source_pages, source_row
from nir_project.core.pdf_layout import pages
from nir_project.data_io import Record


def chunk_for(page: int, quote: str, kind: str = "prose") -> tuple[Record, Record]:
    start = pages()[(DOC, page)].index(quote)
    row = {
        "doc_id": DOC,
        "text": quote,
        "text_locator": {
            "doc_id": DOC,
            "page": page,
            "start": start,
            "end": start + len(quote),
        },
    }
    return row, {"kind": kind, "quote": quote, "start": 0, "end": len(quote)}


def test_card_roster_resets_and_offsets_are_literal() -> None:
    assert len(cards()) == 6
    expected = [(5, 5, 3), (11, 4, 3), (23, 5, 3), (30, 3, 3), (38, 4, 3), (44, 4, 2)]
    for card, (page, g1, g2) in zip(cards(), expected, strict=True):
        assert card["page"] == page
        assert (card["roster"]["1"]["grade"], card["roster"]["2"]["grade"]) == (g1, g2)
        for record in [card["title"], *(r["evidence"] for r in card["roster"].values())]:
            assert pages()[(DOC, record["page"])][record["start"] : record["end"]] == record["text"]


def test_cross_page_graph_scope_does_not_inherit_duration() -> None:
    raw = source_pages()[f"{DOC}:17"]["rows"][0]
    quote = pages()[(DOC, 17)][raw["start"] : raw["end"]]
    row, chunk = chunk_for(17, quote, "labor_graph")
    chunk["table_id"] = raw["table_id"]
    chunk["source_structure"] = source_row(row, chunk)
    scope = card_scope(row, chunk)
    assert scope and scope["title"]["page"] == 11
    rel: Record = {
        "work": {"name": "раскладка облицовочного кирпича", "attributes": {}},
        "resource": {"type": "labor", "name": "каменщик К-2", "grade": None},
        "quote": quote,
    }
    apply(row, chunk, rel)
    assert rel["resource"]["grade"] == 3
    assert rel["resource"]["count"] == 1
    assert rel["work"]["name"] == "раскладка облицовочного кирпича"
    assert rel["work"]["source_graph_columns"]["duration_min"]["text"] == "14.0"
    assert rel["work"]["source_graph_columns"]["labor_cost_person_min"]["text"] == "14.0"


def test_named_step_and_card_proof_are_separate() -> None:
    quote = "Каменщик К-2 лопатой разравнивает грядку раствора для образования постели"
    row, chunk = chunk_for(19, quote)
    rel: Record = {
        "work": {"name": "разравнивание раствора", "attributes": {}},
        "resource": {"type": "equipment", "name": "лопата"},
        "quote": quote,
    }
    apply(row, chunk, rel)
    assert rel["work"]["source_card_title"]["page"] == 11
    assert "Кладка забутки" in rel["work"]["source_section_heading"]["text"]
    assert rel["work"]["source_operation_detail"] == "разравнивание раствора"
    assert "стен средней сложности" in rel["work"]["parent_work"]


def test_condition_equivalence_not_threshold_or_negation() -> None:
    assert canonical_condition("В случае отклонений") == "при отклонении"
    assert canonical_condition("при массе поднимаемого груза до 1.0 т") == "масса груза до 1,0 т"
    assert canonical_condition("масса груза свыше 1,0 т") == "масса груза свыше 1,0 т"
    for s in (
        "без отклонений",
        "не при необходимости",
        "до начала оттаивания",
        "при отклонении более 5 мм",
        "после 14 суток",
    ):
        assert canonical_condition(s) == s


def test_binary_choice_and_compound_are_not_interchangeable() -> None:
    from nir_project._engine.alternative_guard import check_choices

    quote = "Контроль выполняют отвесом или уровнем."
    edges = [
        {"work": {"name": "контроль"}, "resource": {"name": n, "type": "equipment"}, "quote": quote}
        for n in ("отвес", "уровень")
    ]
    result = {"relations": edges}
    check_choices({"text": quote}, result)
    assert edges[0]["variant_id"] == edges[1]["variant_id"]
    group = edges[0]["variant_id"]
    check_choices({"text": quote}, result)
    assert edges[0]["variant_id"] == group
    quote = "Контроль выполняют отвесом и уровнем."
    edges = [
        {"work": {"name": "контроль"}, "resource": {"name": n, "type": "equipment"}, "quote": quote}
        for n in ("отвес", "уровень")
    ]
    check_choices({"text": quote}, {"relations": edges})
    assert not any(e.get("variant_id") for e in edges)


def test_ttk_section_cross_page_and_boundary() -> None:
    from nir_project._engine.operation_hierarchy import section_scope

    doc = "SRC.TTK_WALLS"
    scope = section_scope({"text_locator": {"doc_id": doc, "page": 18, "start": 10}}, {})
    assert scope and scope["title"]["page"] == 15
    # The next explicitly numbered subsection resets the former scope.
    t = pages()[(doc, 23)]
    start = t.index("5.5.")
    scope = section_scope({"text_locator": {"doc_id": doc, "page": 23, "start": start}}, {})
    assert scope and "внутренних" in scope["parent"]
