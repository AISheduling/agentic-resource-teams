"""Reciprocal rank fusion over two search methods."""

from nir_project.retrieval.bm25 import BM25
from nir_project.retrieval.corpus import Fragment, Page
from nir_project.retrieval.vector import VectorIndex


def fuse[T: Page | Fragment](
    rankings: list[list[tuple[T, float]]], k: int, rrf_k: int = 60
) -> list[tuple[T, float]]:
    if k <= 0 or rrf_k <= 0:
        raise ValueError("k and rrf_k must be positive")
    scores: dict[str, float] = {}
    items: dict[str, T] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, (item, _) in enumerate(ranking, start=1):
            if item.id in seen:
                raise ValueError("duplicate ID in ranking")
            seen.add(item.id)
            items[item.id] = item
            scores[item.id] = scores.get(item.id, 0.0) + 1 / (rrf_k + rank)
    ordered = sorted(scores, key=lambda fid: (-scores[fid], fid))
    return [(items[fid], scores[fid]) for fid in ordered[:k]]


class HybridIndex[T: Page | Fragment]:
    def __init__(
        self, bm25: BM25[T], vector: VectorIndex[T], rrf_k: int = 60, candidate_k: int = 20
    ) -> None:
        if rrf_k <= 0 or candidate_k <= 0:
            raise ValueError("invalid fusion parameters")
        if bm25.pages != vector.fragments:
            raise ValueError("indices must share the same corpus and order")
        self.bm25 = bm25
        self.vector = vector
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, k: int = 5) -> list[tuple[T, float]]:
        if not 0 < k <= self.candidate_k:
            raise ValueError("invalid k")
        if not query.strip():
            return []
        return fuse(
            [
                self.bm25.search(query, self.candidate_k),
                self.vector.search(query, self.candidate_k),
            ],
            k,
            self.rrf_k,
        )
