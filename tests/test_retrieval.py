"""Regression tests grouped by behavior."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from nir_project.retrieval.bm25 import BM25
from nir_project.retrieval.corpus import Page, load_pages
from nir_project.retrieval.hybrid import HybridIndex, fuse
from nir_project.retrieval.metrics import aggregate, evaluate_query
from nir_project.retrieval.passages import MAX_CHARS, split_page
from nir_project.retrieval.vector import VectorIndex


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


def test_split_page() -> None:
    page = Page(
        "synthetic",
        1,
        "1 Кладка стен 770 мм 2 Укладка перемычек краном",
    )

    fragments = split_page(page)

    assert len(fragments) == 2
    assert "кран" not in fragments[0].text
    assert "кран" in fragments[1].text


def test_fragment_locator() -> None:
    page = Page(
        "synthetic",
        2,
        "1 Кладка стен 2 Монтаж перемычек",
    )

    fragments = split_page(page)

    for fragment in fragments:
        assert fragment.doc_id == page.doc_id
        assert fragment.page == page.number
        assert fragment.text == page.text[fragment.start : fragment.end]

        locator = page.locator(fragment.start, fragment.end)

        assert locator["quote"] == fragment.text


def test_split_page_without_rows() -> None:
    page = Page("synthetic", 1, "Кирпичная кладка стен")

    fragments = split_page(page)

    assert len(fragments) == 1
    assert fragments[0].text == page.text


def test_split_page_preserves_header() -> None:
    page = Page(
        "synthetic",
        1,
        "Наименование работ 1 Кладка стен 2 Монтаж перемычек",
    )

    fragments = split_page(page)
    assert len(fragments) == 3
    assert fragments[0].text.strip() == "Наименование работ"
    assert "".join(f.text for f in fragments) == page.text


def test_bm25_fragment_search() -> None:
    page = Page(
        "synthetic",
        1,
        "1 Кладка стен 770 мм 2 Укладка перемычек краном",
    )

    fragments = split_page(page)
    index = BM25(fragments)

    hits = index.search("краном", k=1)

    assert len(hits) == 1
    assert hits[0][0].id == fragments[1].id


def fake_encoder(texts: list[str]) -> NDArray[np.float32]:
    vectors = {
        "passage: Кладка стен": [1.0, 0.0],
        "passage: Монтаж перемычек": [0.0, 1.0],
        "query: Возведение стен": [1.0, 0.0],
    }

    return np.asarray(
        [vectors[text] for text in texts],
        dtype=np.float32,
    )


def test_vector_search() -> None:
    pages = [
        Page("s1", 1, "Кладка стен"),
        Page("s2", 1, "Монтаж перемычек"),
    ]

    index = VectorIndex(pages, fake_encoder)
    hits = index.search("Возведение стен", k=1)

    assert len(hits) == 1
    assert hits[0][0].id == "s1:p1"
    assert hits[0][1] == 1.0


def test_vector_empty_query() -> None:
    pages = [Page("s1", 1, "Кладка стен")]
    index = VectorIndex(pages, fake_encoder)

    assert index.search("") == []


def test_vector_fragment_locator() -> None:
    page = Page("s1", 1, "Кладка стен")
    fragments = split_page(page)

    index = VectorIndex(fragments, fake_encoder)
    hits = index.search("Возведение стен", k=1)

    fragment, score = hits[0]

    assert fragment.id == fragments[0].id
    assert fragment.doc_id == page.doc_id
    assert fragment.page == page.number
    assert fragment.text == page.text[fragment.start : fragment.end]
    assert score == 1.0


def test_vector_invalid_k() -> None:
    pages = [Page("s1", 1, "Кладка стен")]
    index = VectorIndex(pages, fake_encoder)

    with pytest.raises(ValueError):
        index.search("Возведение стен", k=0)


def test_vector_empty_corpus() -> None:
    with pytest.raises(ValueError, match="empty corpus"):
        VectorIndex[Page]([], fake_encoder)


def test_vector_ranking() -> None:
    pages = [
        Page("s2", 1, "Монтаж перемычек"),
        Page("s1", 1, "Кладка стен"),
    ]

    index = VectorIndex(pages, fake_encoder)
    hits = index.search("Возведение стен", k=2)

    assert len(hits) == 2
    assert hits[0][0].id == "s1:p1"
    assert hits[1][0].id == "s2:p1"
    assert hits[0][1] == 1.0
    assert hits[1][1] == 0.0


def test_long_fragment_and_offsets() -> None:
    page = Page("s", 1, "Кирпичная кладка " * 100)
    parts = split_page(page)
    assert all(len(p.text) <= MAX_CHARS for p in parts)
    assert "".join(p.text for p in parts) == page.text
    for part in parts:
        assert page.text[part.start : part.end] == part.text


def test_sentence_split() -> None:
    page = Page("s", 1, "Кладка стен. Монтаж перемычек краном.")
    parts = split_page(page)
    assert len(parts) == 2
    assert "кран" not in parts[0].text


def test_rrf_overlap_and_tie() -> None:
    a, b, c = [Page(x, 1, x) for x in ("a", "b", "c")]
    hits = fuse([[(a, 100.0), (b, 1.0)], [(b, 0.9), (a, 0.2), (c, 0.1)]], 3)
    assert [item.id for item, _ in hits] == [a.id, b.id, c.id]
    assert hits[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_hybrid_search() -> None:
    pages = [Page("s1", 1, "Кладка стен"), Page("s2", 1, "Монтаж перемычек")]
    index = HybridIndex(BM25(pages), VectorIndex(pages, fake_encoder))
    hits = index.search("Возведение стен", 2)
    assert hits[0][0] == pages[0]
    assert hits[0][1] == pytest.approx(2 / 61)
    assert index.search("") == []
    with pytest.raises(ValueError):
        index.search("Возведение стен", 21)


def test_partial_is_not_precision() -> None:
    result = evaluate_query(["x", "a"], {"a", "b"}, "partial", 2)
    assert result["known_recall"] == 0.5
    assert result["known_mrr"] == 0.5
    assert result["known_precision_lower_bound"] == 0.5
    assert "precision" not in result


def test_complete_and_no_answer() -> None:
    trace = [
        dict(found=["a"], relevant=["a"], judgment="complete"),
        dict(found=["x"], relevant=[], judgment="no_answer"),
    ]
    result = aggregate(trace, [5])
    assert result["recall@5"] == 1
    assert result["precision@5"] == 0.2
    assert result["mrr@5"] == 1
    assert result["returned_no_answer@5"] == 1
    assert result["recall_n@5"] == 1
    with pytest.raises(ValueError):
        evaluate_query([], set(), "partial", 5)
