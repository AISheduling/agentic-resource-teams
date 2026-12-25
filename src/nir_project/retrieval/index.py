"""Construct an index with reproducibly identified model and parameters."""

import hashlib
import importlib.metadata
from typing import Protocol

from nir_project.data_io import Record
from nir_project.retrieval.bm25 import BM25
from nir_project.retrieval.corpus import Fragment, Page
from nir_project.retrieval.hybrid import HybridIndex
from nir_project.retrieval.vector import MODEL_NAME, VectorIndex

type SearchUnit = Page | Fragment


class SearchIndex(Protocol):
    def search(self, query: str, k: int = 5) -> list[tuple[SearchUnit, float]]: ...


def build_index(cfg: Record, units: list[SearchUnit]) -> tuple[SearchIndex, Record]:
    method = cfg["method"].upper()
    params: Record = {}
    if method in ("BM25", "HYBRID"):
        bm25 = BM25(units, cfg["k1"], cfg["b"])
        params.update(k1=cfg["k1"], b=cfg["b"])
        if method == "BM25":
            return bm25, params
    if method not in ("VECTOR", "HYBRID"):
        raise ValueError(f"Unknown method: {method}")
    from huggingface_hub import HfApi

    from nir_project.retrieval.vector import load_encoder

    model = cfg.get("model", MODEL_NAME)
    revision = cfg.get("model_revision")
    if not revision:
        revision = HfApi().model_info(model).sha
    if not revision:
        raise ValueError("Could not resolve immutable model revision")
    vector = VectorIndex(units, load_encoder(model, revision))
    params.update(
        model=model,
        model_revision=revision,
        sentence_transformers=importlib.metadata.version("sentence-transformers"),
        torch=importlib.metadata.version("torch"),
        vector_sha256=hashlib.sha256(vector.vectors.tobytes()).hexdigest(),
        dimensions=vector.vectors.shape[1],
    )
    if method == "VECTOR":
        return vector, params
    params.update(rrf_k=cfg["rrf_k"], candidate_k=cfg["candidate_k"])
    return HybridIndex(bm25, vector, cfg["rrf_k"], cfg["candidate_k"]), params
