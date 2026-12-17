from pathlib import Path

from nir_project.retrieval.bm25 import BM25
from nir_project.retrieval.corpus import Page, load_pages


def test_order_and_no_results() -> None:
    pages = [Page("s1", 1, "brick brick wall"), Page("s2", 1, "water pipe")]
    index = BM25(pages)
    assert index.search("brick", 1)[0][0].id == "s1:p1"
    assert not index.search("unseen")


def test_page_locator() -> None:
    page = Page("s", 2, "alpha beta")
    assert page.locator(6, 10)["quote"] == "beta"


def test_load_page_markers(tmp_path: Path) -> None:
    (tmp_path / "test.txt").write_text("--- PDF PAGE 1 ---\n alpha   beta\n", encoding="utf-8")
    mapping = tmp_path / "map.json"
    mapping.write_text('{"s":"test.txt"}', encoding="utf-8")
    pages = load_pages(tmp_path, mapping)
    assert pages == [Page("s", 1, "alpha beta")]


def test_work_rows_do_not_mix_operations() -> None:
    from nir_project.retrieval.passages import work_rows

    page = Page(
        "synthetic", 1, "Наименование работ 1 Кладка стен 770 мм 2 Укладка перемычек краном"
    )
    first, second = work_rows(page)
    assert "кран" not in page.text[first[0] : first[1]]
    assert "кран" in page.text[second[0] : second[1]]
