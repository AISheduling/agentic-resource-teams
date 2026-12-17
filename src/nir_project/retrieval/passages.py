"""Conservative segmentation of work-volume tables (not all normative layouts)."""

import re

from nir_project.retrieval.corpus import Page

WORK_ROW = re.compile(
    r"(?<!\S)\d+\s+(?=Кладка|То же|Укладка|Монтаж|Подача|Устройство|Заделка|"
    r"Установка|Разборка|Перемещение|Разгрузка)",
    re.I,
)


def work_rows(page: Page) -> list[tuple[int, int]]:
    starts = [m.start() for m in WORK_ROW.finditer(page.text)]
    return list(zip(starts, [*starts[1:], len(page.text)], strict=True)) if starts else []
