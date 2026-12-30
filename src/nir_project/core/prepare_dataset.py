"""Rebuild inputs using source text only. Legacy context supplies only explicit task norm code."""

import argparse
import re
from pathlib import Path

from nir_project.data_io import Record, read_jsonl, write_jsonl
from nir_project.retrieval.corpus import Page, load_pages, normalized


def prepare_row(row: Record, pages: list[Page]) -> Record:
    doc = [p for p in pages if p.doc_id == row["doc_id"] and p.number <= row["page"]]
    page = next(p for p in doc if p.number == row["page"])
    snippet = normalized(row["text"])
    start = page.text.find(snippet)
    if start < 0 or page.text.find(snippet, start + 1) >= 0:
        raise ValueError(f"{row['fragment_id']}: fragment missing or ambiguous")
    locators = []
    target = None
    if row["doc_id"] == "SRC.GESN_2022":
        # Target is a query parameter, never a manually written work description.
        m = re.search(r"целевой столбец (\d{2}-\d{2}-\d{3}-\d{2})", row.get("context") or "")
        target = m[1] if m else None
        if target:
            prefix = target.rsplit("-", 1)[0]
            for p in reversed(doc):
                # Only the source definition in the norm list, not incidental code mentions.
                definitions = list(
                    re.finditer(
                        rf"(Кладка [^:]+?:)\s*((?:{prefix}-\d{{2}}\s+[^:]+?)+)"
                        rf"(?=Кладка |Заполнение |Код ресурса|$)",
                        p.text,
                        re.I,
                    )
                )
                found = next((x for x in definitions if target in x[0]), None)
                if found:
                    code_match = re.search(rf"{target}\s+(.+?)(?=\s+{prefix}-\d{{2}}|$)", found[0])
                    if code_match:
                        locators.append(p.locator(found.start(1), found.end(1)))
                        locators.append(
                            p.locator(
                                found.start() + code_match.start(), found.start() + code_match.end()
                            )
                        )
                        meas = list(
                            re.finditer(r"Измеритель:\s*(?:\d+\s+)?м[23]", p.text[: found.start()])
                        )
                        if meas:
                            locators.append(p.locator(meas[-1].start(), meas[-1].end()))
                        break
            headers = list(
                re.finditer(
                    r"Код ресурса Наименование элемента затрат Ед\. изм\. "
                    r"(?:\d{2}-\d{2}-\s*\d{3}-\d{2}\s*)+",
                    page.text[:start],
                )
            )
            if headers:
                header = headers[-1]
                locators.append(page.locator(header.start(), header.end()))
            # An unlocated header or definition prevents quantitative evaluation.
            if len(locators) != 4:
                raise ValueError(f"{row['fragment_id']}: target norm definition/header not located")
    elif row["doc_id"] == "SRC.LABOR_7353":
        for p in reversed(doc):
            heading = re.search(
                r"Кладка .+?(?=\s+1\s+Назначение)", p.text[:start] if p == page else p.text
            )
            if heading:
                locators.append(p.locator(heading.start(), heading.end()))
                break
    else:
        # Document title/area of application, not a hand-written work name.
        first = doc[0]
        heading = re.search(
            r"КИРПИЧНАЯ КЛАДКА .+?(?=\s+(?:СОДЕРЖАНИЕ|1\s*[. ]\s*ОБЩ|1\s*[. ]\s*ОБЛАСТЬ))",
            first.text,
        )
        if heading:
            locators.append(first.locator(heading.start(), heading.end()))
    return dict(
        fragment_id=row["fragment_id"],
        doc_id=row["doc_id"],
        page=row["page"],
        text=snippet,
        text_locator=page.locator(start, start + len(snippet)),
        context="\n".join(str(x["quote"]) for x in locators) or None,
        context_locators=locators,
        target_norm_code=target,
        relations=row["relations"],
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    a = p.parse_args()
    pages = load_pages(a.corpus, Path("configs/corpus_map.json"))
    write_jsonl(a.output, [prepare_row(r, pages) for r in read_jsonl(a.input)])


if __name__ == "__main__":
    main()
