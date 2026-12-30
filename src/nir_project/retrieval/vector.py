"""Domain-specific vector retrieval with cosine similarity."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from nir_project.retrieval.corpus import Fragment, Page

MODEL_NAME = "RamsesDIIP/me5-large-construction-esp-cat-v2"
type Encoder = Callable[[list[str]], NDArray[np.float32]]


def load_encoder(model_name: str = MODEL_NAME, revision: str | None = None) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, revision=revision, trust_remote_code=False)

    def encode(texts: list[str]) -> NDArray[np.float32]:
        for text in texts:
            length = len(model.tokenizer.encode(text, truncation=False))
            if length > model.max_seq_length:
                raise ValueError("Text exceeds model token limit")
        return np.asarray(
            model.encode(
                texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )

    return encode


def checked_vectors(vectors: NDArray[np.float32], n: int) -> NDArray[np.float32]:
    if vectors.ndim != 2 or vectors.shape[0] != n or vectors.shape[1] == 0:
        raise ValueError("invalid encoder shape")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise ValueError("invalid embeddings")
    return np.asarray(vectors / norms, dtype=np.float32)


class VectorIndex[T: Page | Fragment]:
    def __init__(self, fragments: list[T], encoder: Encoder) -> None:
        if not fragments:
            raise ValueError("empty corpus")
        if len({f.id for f in fragments}) != len(fragments):
            raise ValueError("duplicate IDs")
        self.fragments = fragments
        self.encoder = encoder
        self.vectors = checked_vectors(
            encoder([f"passage: {f.text}" for f in fragments]), len(fragments)
        )

    def search(self, query: str, k: int = 5) -> list[tuple[T, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        if not query.strip():
            return []
        query_vector = checked_vectors(self.encoder([f"query: {query}"]), 1)[0]
        scores = self.vectors @ query_vector
        indices = sorted(
            range(len(self.fragments)), key=lambda i: (-float(scores[i]), self.fragments[i].id)
        )[:k]
        return [(self.fragments[i], float(scores[i])) for i in indices]
