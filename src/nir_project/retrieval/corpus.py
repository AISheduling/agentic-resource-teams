"""Page snapshots and reversible offsets in whitespace-normalized text."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from nir_project.data_io import Record


def normalized(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class Page:
    doc_id: str
    number: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_id}:p{self.number}"

    def locator(self, start: int, end: int) -> Record:
        if not 0 <= start < end <= len(self.text):
            raise ValueError("invalid locator")
        return dict(
            doc_id=self.doc_id,
            page=self.number,
            start=start,
            end=end,
            quote=self.text[start:end],
            offset_basis="whitespace_normalized_page",
        )


@dataclass(frozen=True)
class Fragment:
    id: str
    doc_id: str
    page: int
    text: str
    start: int
    end: int


def load_pages(root: Path, corpus_map: Path) -> list[Page]:
    mapping = json.loads(corpus_map.read_text(encoding="utf-8"))
    pages: list[Page] = []
    for doc_id, filename in sorted(mapping.items()):
        path = root / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing corpus: {path}. See data/README.md")
        parts = re.split(r"--- PDF PAGE (\d+) ---", path.read_text(encoding="utf-8"))
        if len(parts) < 3:
            raise ValueError(f"missing page markers: {path}")
        pages.extend(
            Page(doc_id, int(n), normalized(t))
            for n, t in zip(parts[1::2], parts[2::2], strict=True)
        )
    if len({p.id for p in pages}) != len(pages):
        raise ValueError("duplicate page IDs")
    return pages
