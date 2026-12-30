"""Physical source cases; no model, reference annotations or network."""

from nir_project._engine.masonry_recovery import method_options, recover, repair_existing
from nir_project._engine.operation_frames import edge
from nir_project.core.pdf_layout import pages
from nir_project.data_io import Record

DOC = "SRC.TK_INNER_380"


def internal(page: int, quote: str) -> tuple[Record, Record]:
    title = "КИРПИЧНАЯ КЛАДКА ВНУТРЕННИХ СТЕН"
    p = pages()[(DOC, page)]
    start = p.index(quote)
    row = {
        "doc_id": DOC,
        "text": quote,
        "text_locator": {"doc_id": DOC, "page": page, "start": start, "end": start + len(quote)},
        "context_locators": [{"doc_id": DOC, "page": 1, "start": 22, "end": 54, "quote": title}],
    }
    return row, {"kind": "prose", "quote": quote, "start": 0, "end": len(quote)}


def test_explicit_mortar_methods_are_complete_choice() -> None:
    text = pages()[(DOC, 12)]
    a = text.index("3.3 Конструкции")
    b = text.index("3.3.1 Противоморозные", a)
    row, c = internal(12, text[a:b].strip())
    result = list(method_options(row, [c], []))
    assert len(result) == 1
    choices = result[0][1]
    assert len(choices) == 3
    assert len({r["variant_id"] for r in choices}) == 1
    assert choices[0]["resource"]["technical_characteristics"]["minimum_grade"] == 50
    assert choices[2]["resource"]["technical_characteristics"]["minimum_grade"] == 10
    assert not list(method_options(row, [c], choices))


def test_caption_and_explanatory_text_do_not_create_material_links() -> None:
    p = pages()[(DOC, 9)]
    quote = p[p.index("Рисунок 11") :].strip()
    row, c = internal(9, quote)
    assert not list(recover(row, [c], []))


def test_quantified_angle_not_figure_index() -> None:
    text = pages()[(DOC, 13)]
    a = text.index("Несущую способность кирпичных столбов")
    b = text.index("Усиление несущей способности простенков", a)
    q = text[a:b].strip()
    row, c = internal(13, q)
    r = edge("временное усиление кирпичных столбов", "стальной уголок", "material", q)
    assert repair_existing(row, c, r)
    assert r["resource"]["quantity"] == 4
    assert r["resource"]["unit"] == "шт."
