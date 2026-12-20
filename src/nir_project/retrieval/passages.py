"""Conservative segmentation of work-volume tables (not all normative layouts)."""

import re

from nir_project.retrieval.corpus import Fragment, Page

WORK_ROW = re.compile(
    r"(?<!\S)\d+\s+(?=Кладка|То же|Укладка|Монтаж|Подача|Устройство|Заделка|"
    r"Установка|Разборка|Перемещение|Разгрузка)",
    re.I,
)


def work_rows(page: Page) -> list[tuple[int, int]]:
    starts = [m.start() for m in WORK_ROW.finditer(page.text)]
    return list(zip(starts, [*starts[1:], len(page.text)], strict=True)) if starts else []
    

def split_page(page: Page) -> list[Fragment]:
    rows = work_rows(page)
    if not rows:
        rows = [(0, len(page.text))]
    elif rows[0][0] > 0:
        rows.insert(0, (0, rows[0][0]))
    fragments = []
    for start, end in rows:
        text = page.text[start:end]
        if not text.strip():
            continue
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
