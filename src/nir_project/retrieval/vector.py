from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from nir_project.retrieval.corpus import Fragment, Page

MODEL_NAME = "RamsesDIIP/me5-large-construction-esp-cat-v2"
type Encoder = Callable[[list[str]], NDArray[np.float32]]

def load_encoder(
        model_name: str = MODEL_NAME,
        revision: str | None = None,
) -> Encoder:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, revision=revision)
    def encode(texts: list[str]) -> NDArray[np.float32]:
        for text in texts:
            length = len(
                model.tokenizer.encode(
                    text,
                    truncation=False
                )
            )
            if length > model.max_seq_length:
                raise ValueError("Text exceeds model token limit")
        
        return np.asarray(
            model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
        ),
        dtype=np.float32,
    )
    return encode

class VectorIndex[T: Page | Fragment]:
    def __init__(
        self,
        fragments: list[T],
        encoder: Encoder,
    ) -> None:
        if not fragments:
            raise ValueError("empty corpus")
        self.fragments = fragments
        self.encoder = encoder
        self.vectors = encoder(
            [f'passage: {f.text}' for f in fragments]
        )
    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[T, float]]:
        if k <= 0:
            raise ValueError("k must be positive")       
        if not query.strip():
            return [] 
        query_vector = self.encoder(
            [f"query: {query}"]
        )[0]
        scores = self.vectors @ query_vector
        indices = sorted(
            range(len(self.fragments)),
            key=lambda i: (
                -float(scores[i]),
                self.fragments[i].id,
            ),
        )[:k]

        return [
            (self.fragments[i], float(scores[i]))
            for i in indices
        ]