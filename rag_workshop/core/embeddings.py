from functools import lru_cache
from typing import Iterable, List

import numpy as np


@lru_cache(maxsize=1)
def _load_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Sentence Transformers is not installed. Run: pip install sentence-transformers") from exc
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(f"Could not load embedding model '{model_name}': {exc}") from exc


class EmbeddingGenerator:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name

    def embed(self, texts: Iterable[str]) -> np.ndarray:
        items = [text.strip() for text in texts if text and text.strip()]
        if not items:
            return np.empty((0, 384), dtype=np.float32)
        model = _load_model(self.model_name)
        vectors = model.encode(items, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)
