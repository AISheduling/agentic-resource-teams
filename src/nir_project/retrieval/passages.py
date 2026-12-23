"""Conservative source spans; flattened tables remain ambiguous."""

import re

from nir_project.retrieval.corpus import Fragment, Page

WORK_ROW = re.compile(
    r"(?<!\S)\d+\s+(?=Кладка|То же|Укладка|Монтаж|Подача|Устройство|Заделка|"
    r"Установка|Разборка|Перемещение|Разгрузка)",
    re.I,
)
SECTION_START = re.compile(r"(?<!\S)\d+\.\d+\.?\s+(?=[А-ЯЁ])")
SENTENCE_END = re.compile(r"[.!?]\s+(?=[А-ЯЁA-Z])")
MAX_CHARS = 600
SEGMENTATION_VERSION = "rows-sections-sentences-600-v2"


def work_rows(page: Page) -> list[tuple[int, int]]:
    starts = [m.start() for m in WORK_ROW.finditer(page.text)]
    return list(zip(starts, [*starts[1:], len(page.text)], strict=True)) if starts else []


def bounded_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    while end - start > MAX_CHARS:
        limit = start + MAX_CHARS
        cut = text.rfind(" ", start, limit)
        cut = cut + 1 if cut > start else limit
        spans.append((start, cut))
        start = cut
    if start < end:
        spans.append((start, end))
    return spans


def split_page(page: Page) -> list[Fragment]:
    rows = work_rows(page)
    if not rows:
        starts = sorted(
            {
                0,
                *(m.end() for m in SENTENCE_END.finditer(page.text)),
                *(m.start() for m in SECTION_START.finditer(page.text)),
            }
        )
        rows = list(zip(starts, [*starts[1:], len(page.text)], strict=True))
    elif rows[0][0] > 0:
        rows.insert(0, (0, rows[0][0]))
    fragments = []
    for row_start, row_end in rows:
        for start, end in bounded_spans(page.text, row_start, row_end):
            text = page.text[start:end]
            if text.strip():
                fragments.append(
                    Fragment(
                        id=f"{page.id}:{start}-{end}",
                        doc_id=page.doc_id,
                        page=page.number,
                        text=text,
                        start=start,
                        end=end,
                    )
                )
    return fragments
